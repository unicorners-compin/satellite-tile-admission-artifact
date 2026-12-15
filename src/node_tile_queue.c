#include "node_tile_queue.h"
#include <stdlib.h>

uint64_t nt_capacity_draw(struct nt_queue *q)
{
    uint64_t x=q->rng_state ? q->rng_state : 101;
    x^=x>>12;x^=x<<25;x^=x>>27;q->rng_state=x;
    return x*2685821657736338717ULL;
}
static uint64_t victim_draw(struct nt_queue *q)
{
    uint64_t x=q->victim_rng_state ? q->victim_rng_state : 991;
    x^=x>>12;x^=x<<25;x^=x>>27;q->victim_rng_state=x;
    return x*2685821657736338717ULL;
}

static void observe(struct nt_queue *q, struct nt_packet *p, enum nt_reason reason)
{ if (q->observe) q->observe(q->observer, q, p, reason); }
static void remove_packet(struct nt_queue *q, struct nt_packet *p, struct nt_packet *prev, enum nt_reason reason)
{
    if (prev) prev->next = p->next; else q->head = p->next;
    if (q->tail == p) q->tail = prev;
    q->bytes -= p->length; q->count--; observe(q,p,reason); free(p);
}
int nt_offer(struct nt_queue *q, struct nt_packet *p, int protect)
{
    if (!p->length || p->length > NT_FRAME_SIZE || p->length > q->limit) goto reject;
    if (q->bytes > q->limit-p->length) {
        if(q->random_capacity) {
            uint64_t key=p->capacity_key;
            while(q->bytes>q->limit-p->length) {
                uint64_t pick=key%(q->count+1);
                if(pick==q->count)goto reject;
                struct nt_packet *v=q->head,*prev=NULL;
                while(pick--){prev=v;v=v->next;}
                remove_packet(q,v,prev,NT_RANDOM_EVICT);q->random_evictions++;
                key=victim_draw(q);
            }
            goto append;
        }
        if (!protect || !p->scored) goto reject;
        uint64_t available = q->limit-p->length, reclaim = 0;
        for (struct nt_packet *v = q->head; v; v = v->next)
            if (v->scored && v->score < p->score) reclaim += v->length;
        if (reclaim < q->bytes-available) goto reject;
        /* Preflight above is atomic: failed admission never evicts old packets.
         * Strictly lower scores only; newest loses among equal-score victims. */
        while (q->bytes > available) {
            struct nt_packet *victim = NULL, *before = NULL, *prev = NULL;
            for (struct nt_packet *v = q->head; v; prev = v, v = v->next)
                if (v->scored && v->score < p->score && (!victim || v->score <= victim->score))
                    { victim = v; before = prev; }
            remove_packet(q, victim, before, NT_EVICT); q->evictions++;
        }
    }
append:
    p->next = NULL;
    if (q->tail) q->tail->next = p; else q->head = p;
    q->tail = p; q->bytes += p->length; q->count++;
    if (q->bytes > q->high_water) q->high_water = q->bytes;
    observe(q,p,NT_ADMIT);
    return 1;
reject:
    q->incoming_drops++; observe(q,p,NT_REJECT); free(p); return 0;
}
struct nt_packet *nt_pop(struct nt_queue *q)
{
    struct nt_packet *p = q->head;
    if (p) {
        q->head = p->next; if (!q->head) q->tail = NULL;
        q->bytes -= p->length; q->count--; p->next = NULL;
    }
    return p;
}
void nt_clear(struct nt_queue *q) { struct nt_packet *p; while ((p = nt_pop(q))) free(p); }
void nt_clear_reason(struct nt_queue *q, enum nt_reason reason)
{ struct nt_packet *p; while ((p=nt_pop(q))) { observe(q,p,reason); free(p); } }
void nt_configure(struct nt_queue *q, struct node_link_fact f, uint64_t now)
{
    if (!f.connected) { q->connectivity_drops += q->count; nt_clear_reason(q,NT_LINK_PURGE); }
    q->physical_limit = f.connected ? f.queue_bytes : 0;
    q->limit = q->admission_enabled ? nt_admission_limit(q->physical_limit,f.rate_bps) : q->physical_limit;
    /* A changed physical queue budget cannot leave unbounded old occupancy.
     * Prefer scored low-value victims; unknowns only as a last-resort tail drop. */
    while (q->bytes > q->limit) {
        if(q->random_capacity) {
            uint64_t pick=victim_draw(q)%q->count;
            struct nt_packet *v=q->head,*prev=NULL;
            while(pick--){prev=v;v=v->next;}
            remove_packet(q,v,prev,NT_RESIZE);q->resize_drops++;continue;
        }
        struct nt_packet *v = NULL, *before = NULL, *prev = NULL;
        for (struct nt_packet *p = q->head; p; prev = p, p = p->next)
            if ((p->scored && (!v || !v->scored || p->score <= v->score)) ||
                (!p->scored && (!v || !v->scored))) { v = p; before = prev; }
        remove_packet(q, v, before, NT_RESIZE); q->resize_drops++;
    }
    uint64_t burst = f.burst_bytes < NT_FRAME_SIZE ? f.burst_bytes : NT_FRAME_SIZE;
    if (q->rate_bps != f.rate_bps || q->burst_bytes != burst || !q->updated_ns || !f.connected) {
        q->tokens = 0; q->updated_ns = now;
    }
    q->rate_bps = f.rate_bps; q->burst_bytes = burst;
    if (q->admission_enabled) nt_admission_reconfigure(q,now);
}
int nt_can_send(struct nt_queue *q, uint64_t now)
{
    if (!q->head || !q->limit) return 0;
    if (!q->rate_bps) return 1; /* Same as host: zero rate means unlimited. */
    if (now > q->updated_ns) {
        q->tokens += (long double)(now-q->updated_ns)*q->rate_bps/8000000000.0L;
        if (q->tokens > q->burst_bytes) q->tokens = q->burst_bytes;
        q->updated_ns = now;
    }
    return q->tokens >= q->head->length;
}
void nt_sent(struct nt_queue *q, uint32_t length) { if (q->rate_bps) q->tokens -= length; }
