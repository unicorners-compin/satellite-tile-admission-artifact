/* Round-3 extended causal egress simulator (backward-compatible with
 * node_period_replay.c). Adds:
 *  1) Configurable smooth controller parameters (T, D, H) for stability/sensitivity sweeps;
 *  2) Transmission-time-aware deadline dropping (drop_mode 0/1/2/3);
 *  3) Configurable tile geometry (tiles_per_object, frame_bytes) for 8x8/16x16/32x32;
 *  4) Generic packet-event driver pr_run_packets for true multi-hop cascades;
 *  5) High-resolution trajectory sampling pr_set_trace for step-response plots.
 */
#include "node_tile_queue.h"
#include "node_cached_gate.h"
#include "node_aifo_reference.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static struct nt_queue q;
static struct nt_cached_gate gate;
static uint64_t now, delay_ns, deadline_ns, offered, filtered, tx, nonfull;
static uint64_t *starts, *rx, *waits;
static uint8_t *masks, *reasons;
static unsigned objects, tiles_per_obj = 256, frame_bytes = 974;
static int mode; /* 0 curve, 1 fixed, 2 ordinary, 3 pushout, 4 AIFO,
                  * 5 PACKS, 6 smooth gate, 7 smooth + pushout. */
static int drop_mode; /* 0: off
                       * 1: propagation-only (now + delay > start + deadline)
                       * 2: token-wait lookahead + propagation
                       * 3: wire serialization + token-wait + propagation (rx += ser_ns) */
static uint64_t deadline_drops, control_time;
static double capacity_estimate;
static double smooth_T = 1.0, smooth_D = 0.25, smooth_H = 0.75;
static uint16_t rank_window[16];
static unsigned rank_used, rank_next, priority_queues = 4;
static struct na_window aifo;
static unsigned aifo_stride = 15;
static long double pressure_area;
static uint64_t fixed_queue_bytes;
static uint64_t custom_delay_ns = 20000000ULL;

void r3_deadline_drop(int m) { drop_mode = m; }
void r3_queue_override(uint64_t bytes) { fixed_queue_bytes = bytes; }
void r3_smooth_params(double T_s, double D_s, double H_s) {
    assert(T_s > 0.0 && D_s > 0.0 && H_s > 0.0);
    smooth_T = T_s; smooth_D = D_s; smooth_H = H_s;
}
void r3_tile_geometry(unsigned tpo, unsigned fbytes) {
    assert(tpo > 0 && fbytes > 0 && fbytes <= NT_FRAME_SIZE);
    tiles_per_obj = tpo; frame_bytes = fbytes;
}
void r3_set_delay(uint64_t ns) { custom_delay_ns = ns; }
void r3_extra(uint64_t *values) { values[0] = deadline_drops; }

static uint64_t packet_ser_ns(uint32_t len) {
    if (!q.rate_bps) return 0;
    return (uint64_t)ceill((long double)len * 8000000000.0L / (long double)q.rate_bps);
}

static uint64_t packet_wait_tok_ns(uint32_t len) {
    if (!q.rate_bps) return 0;
    if (q.tokens >= (long double)len) return 0;
    return (uint64_t)ceill(((long double)len - q.tokens) * 8000000000.0L / (long double)q.rate_bps);
}

static int packs_queue(uint16_t score, uint64_t length) {
    rank_window[rank_next] = score;
    rank_next = (rank_next + 1) % 16;
    if (rank_used < 16) rank_used++;
    unsigned better = 0;
    for (unsigned i = 0; i < rank_used; i++) better += rank_window[i] > score;
    uint64_t used[8] = {0};
    for (struct nt_packet *v = q.head; v; v = v->next) used[v->trace.direction] += v->length;
    double free_sum = 0;
    for (unsigned i = 0; i < priority_queues; i++) {
        uint64_t cap = q.limit / priority_queues + (i < q.limit % priority_queues);
        uint64_t avail = used[i] < cap ? cap - used[i] : 0;
        free_sum += avail;
        if (length <= avail && (double)better / rank_used <= free_sum / (0.9 * fmax(1.0, (double)q.limit)))
            return (int)i;
    }
    return -1;
}

static void packs_reorder(struct nt_packet *p) {
    struct nt_packet *prev = NULL, *v = q.head;
    while (v && v != p) { prev = v; v = v->next; }
    assert(v == p);
    if (prev) prev->next = NULL; else q.head = NULL;
    q.tail = prev;
    prev = NULL; v = q.head;
    while (v && v->trace.direction <= p->trace.direction) { prev = v; v = v->next; }
    p->next = v;
    if (prev) prev->next = p; else q.head = p;
    if (!v) q.tail = p;
}

static void smooth_control(uint64_t time, uint64_t observation) {
    double c = (double)observation;
    double alpha = exp(-(double)(time - control_time) / (smooth_T * 1e9));
    capacity_estimate = fmin(c, c + (capacity_estimate - c) * alpha);
    control_time = time;
    double target = fmin(capacity_estimate * smooth_D / 8.0, (double)q.limit * 0.5);
    double budget = fmax(0.0, capacity_estimate - 8.0 * fmax(0.0, (double)q.bytes - target) / smooth_H);
    double offered_bps = (double)tiles_per_obj * (double)frame_bytes * 8.0;
    double keep = fmin(1.0, budget / offered_bps);
    gate.threshold = (uint16_t)ceil(1000.0 * (1.0 - keep));
    gate.revision++; gate.published_ns = time;
}

static void integral(uint64_t until) {
    assert(until >= now);
    if (q.rate_bps) {
        long double excess = (long double)q.bytes * 8.0L / (long double)q.rate_bps - 0.75L;
        if (excess > 0) pressure_area += excess * (until - now) / 1000000000.0L;
    }
    now = until;
}

static void record(void *unused, struct nt_queue *queue, struct nt_packet *p, enum nt_reason why) {
    (void)unused; (void)queue;
    unsigned k = p->trace.object_id * tiles_per_obj + p->trace.tile_y;
    assert(k < objects * tiles_per_obj);
    reasons[k] = why;
}

static int is_doomed(struct nt_packet *p) {
    if (!drop_mode) return 0;
    uint64_t dl = starts[p->trace.object_id] + deadline_ns;
    if (drop_mode == 1) {
        return now + delay_ns > dl;
    } else if (drop_mode == 2) {
        uint64_t wt = packet_wait_tok_ns(p->length);
        return now + wt + delay_ns > dl;
    } else {
        uint64_t wt = packet_wait_tok_ns(p->length);
        uint64_t sr = packet_ser_ns(p->length);
        return now + wt + sr + delay_ns > dl;
    }
}

static void advance(uint64_t until) {
    assert(until >= now);
    while (q.head && now <= until) {
        (void)nt_can_send(&q, now);
        if (is_doomed(q.head)) {
            struct nt_packet *p = nt_pop(&q);
            unsigned k = p->trace.object_id * tiles_per_obj + p->trace.tile_y;
            reasons[k] = 15; deadline_drops++; free(p); continue;
        }
        if (nt_can_send(&q, now)) {
            struct nt_packet *p = nt_pop(&q);
            nt_sent(&q, p->length);
            unsigned k = p->trace.object_id * tiles_per_obj + p->trace.tile_y;
            uint64_t sr = (drop_mode == 3) ? packet_ser_ns(p->length) : 0;
            waits[k] = now - p->trace.enqueued_ns;
            rx[k] = now + sr + delay_ns;
            masks[k] = rx[k] <= starts[p->trace.object_id] + deadline_ns;
            reasons[k] = NT_TX_SUBMIT; tx++; free(p); continue;
        }
        if (now == until || !q.limit) break;
        uint64_t dt = (uint64_t)ceill(((long double)q.head->length - q.tokens) * 8000000000.0L / (long double)q.rate_bps);
        if (!dt) dt = 1;
        if (dt > until - now) break;
        integral(now + dt);
    }
    integral(until);
    (void)nt_can_send(&q, now);
}

void r3_reset(unsigned n, const uint64_t *source, uint64_t rate, uint64_t seed, int method,
              uint16_t fixed, const double *logs, const uint16_t *thresholds) {
    nt_clear(&q); nt_admission_destroy(&q); memset(&q, 0, sizeof(q));
    free(starts); free(rx); free(waits); free(masks); free(reasons);
    objects = n; mode = method; now = offered = filtered = tx = nonfull = 0; pressure_area = 0;
    na_reset(&aifo, aifo_stride);
    deadline_drops = control_time = 0; rank_used = rank_next = 0;
    double offered_bps = (double)tiles_per_obj * (double)frame_bytes * 8.0;
    capacity_estimate = fmin((double)rate, offered_bps / 2.0);
    size_t total = (size_t)n * (size_t)tiles_per_obj;
    starts = malloc(n * sizeof(uint64_t));
    rx = calloc(total, sizeof(uint64_t));
    waits = calloc(total, sizeof(uint64_t));
    masks = calloc(total, 1);
    reasons = calloc(total, 1);
    assert(starts && rx && waits && masks && reasons);
    memcpy(starts, source, n * sizeof(uint64_t));
    delay_ns = custom_delay_ns; deadline_ns = 1000000000ULL;
    q.random_capacity = (method != 3 && method != 7);
    q.rng_state = seed; q.victim_rng_state = seed ^ 0x9e3779b97f4a7c15ULL; q.observe = record;
    nt_configure(&q, (struct node_link_fact){.connected = 1, .rate_bps = rate,
        .queue_bytes = fixed_queue_bytes ? fixed_queue_bytes : nt_admission_limit(4 * 1024 * 1024, rate),
        .burst_bytes = 2048}, 0);
    memset(&gate, 0, sizeof(gate)); gate.period_ns = 1;
    memcpy(gate.log_rates, logs, 4 * sizeof(double));
    memcpy(gate.thresholds, thresholds, 4 * sizeof(uint16_t));
    if (method == 0) nt_gate_start(&gate, 0, rate);
    else { gate.threshold = (method == 1) ? fixed : 0; gate.revision = 1; }
    if (mode == 6 || mode == 7) smooth_control(0, (uint64_t)capacity_estimate);
}

void r3_physical(uint64_t time, uint64_t rate) {
    advance(time);
    if (rate == q.rate_bps) return;
    nt_configure(&q, (struct node_link_fact){.connected = 1, .rate_bps = rate,
        .queue_bytes = fixed_queue_bytes ? fixed_queue_bytes : nt_admission_limit(4 * 1024 * 1024, rate),
        .burst_bytes = 2048}, time);
}

void r3_control_observation(uint64_t time, uint64_t observation) {
    advance(time);
    if (mode == 0) { gate.next_ns = time; (void)nt_gate_tick(&gate, time, observation); }
    if (mode == 6 || mode == 7) smooth_control(time, observation);
}

void r3_offer_one(unsigned object, unsigned tile, uint16_t score, uint64_t ready) {
    assert(object < objects && tile < tiles_per_obj && score <= 1000);
    advance(ready); offered++;
    struct nt_packet *p = calloc(1, sizeof(*p)); assert(p);
    p->length = frame_bytes; p->scored = (mode != 2); p->score = score;
    p->trace.object_id = object; p->trace.tile_y = (uint16_t)tile; p->trace.tile_x = 0;
    p->trace.enqueued_ns = ready;
    if (q.random_capacity) p->capacity_key = nt_capacity_draw(&q);
    int priority = (mode == 5) ? packs_queue(score, p->length) : 0;
    if (((mode == 0 || mode == 1 || mode == 6 || mode == 7) && !nt_gate_allows(&gate, p->scored, p->score)) ||
        (mode == 4 && !na_admit(&aifo, score, q.bytes, q.limit, p->length)) || priority < 0) {
        filtered++; if (q.bytes + p->length <= q.limit) nonfull++;
        reasons[(size_t)object * tiles_per_obj + tile] = NT_THRESHOLD_DROP;
        free(p); return;
    }
    p->trace.direction = (uint8_t)priority;
    int accepted = nt_offer(&q, p, mode == 3 || mode == 7);
    if (mode == 5 && accepted) packs_reorder(p);
}

void r3_observe_state(uint64_t time, double *values) {
    advance(time);
    values[0] = (double)q.rate_bps;
    values[1] = capacity_estimate;
    values[2] = (double)gate.threshold;
    values[3] = (double)q.bytes;
    values[4] = (double)q.limit;
    values[5] = q.rate_bps ? (double)q.bytes * 8.0 / (double)q.rate_bps : 0.0;
}

void r3_finish(uint64_t time, uint8_t *mask, uint64_t *arrival, uint64_t *waiting,
               uint8_t *why, uint64_t *stats, double *pressure) {
    advance(time);
    size_t total = (size_t)objects * (size_t)tiles_per_obj;
    memcpy(mask, masks, total);
    memcpy(arrival, rx, total * sizeof(uint64_t));
    memcpy(waiting, waits, total * sizeof(uint64_t));
    memcpy(why, reasons, total);
    uint64_t s[] = {offered, filtered, tx, q.count, q.incoming_drops,
                    q.random_evictions, q.evictions, q.resize_drops, nonfull};
    memcpy(stats, s, sizeof(s));
    *pressure = (double)(pressure_area / (time / 1000000000.0L));
    assert(offered == filtered + tx + q.count + q.incoming_drops +
                      q.random_evictions + q.evictions + q.resize_drops + deadline_drops);
}

void r3_run_packets(unsigned count, const uint32_t *obj_ids, const uint32_t *tile_ids,
                    const uint64_t *ready, const uint16_t *scores,
                    unsigned np, const uint64_t *physical_time, const uint64_t *rates,
                    unsigned nc, const uint64_t *control_times, const uint64_t *observations) {
    unsigned a = 0, b = 0, c = 0;
    while (a < count || b < np || c < nc) {
        uint64_t t = a < count ? ready[a] : UINT64_MAX;
        if (c < nc && control_times[c] <= t) t = control_times[c];
        if (b < np && physical_time[b] <= t) { r3_physical(physical_time[b], rates[b]); b++; }
        else if (c < nc && control_times[c] <= t) { r3_control_observation(control_times[c], observations[c]); c++; }
        else { r3_offer_one(obj_ids[a], tile_ids[a], scores[a], ready[a]); a++; }
    }
}
