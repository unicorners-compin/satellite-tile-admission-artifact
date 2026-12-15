#define _GNU_SOURCE
#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "tile_bnn_native.h"
#include "node_period_replay.h"

/* Standalone portable benchmark:
 * 1) Loads a 5,096 B packed tile BNN model and benchmarks single-tile inference + CDF.
 * 2) Benchmarks end-to-end decision paths (BNN + backend admission/pushout).
 * 3) Audits O(1) two-level bitmap bucket pushout vs O(N) scan with exact victim
 *    identity equivalence for N in {8, 16, 64, 128, 512, 1024, 4096}.
 * Uses deterministic synthetic RGB/SWIR tiles so no unlicensed images are needed.
 */

#define MAXN 4096
#define LEVELS 1001

struct bucket {
    int head[LEVELS], tail[LEVELS], next[MAXN], prev[MAXN];
    uint16_t score[MAXN];
    uint64_t bits[16], top;
};

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ULL + (uint64_t)t.tv_nsec;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return *s = x;
}

static void bucket_init(struct bucket *b) {
    memset(b, 0, sizeof(*b));
    memset(b->head, -1, sizeof(b->head));
    memset(b->tail, -1, sizeof(b->tail));
}

static void link_node(struct bucket *b, int i, unsigned score) {
    b->score[i] = (uint16_t)score;
    b->prev[i] = b->tail[score];
    b->next[i] = -1;
    if (b->tail[score] >= 0) b->next[b->tail[score]] = i;
    else b->head[score] = i;
    b->tail[score] = i;
    b->bits[score / 64] |= 1ULL << (score % 64);
    b->top |= 1ULL << (score / 64);
}

static void unlink_node(struct bucket *b, int i) {
    unsigned s = b->score[i];
    int p = b->prev[i], n = b->next[i];
    if (p >= 0) b->next[p] = n; else b->head[s] = n;
    if (n >= 0) b->prev[n] = p; else b->tail[s] = p;
    if (b->head[s] < 0) {
        b->bits[s / 64] &= ~(1ULL << (s % 64));
        if (!b->bits[s / 64]) b->top &= ~(1ULL << (s / 64));
    }
}

static int bucket_replace(struct bucket *b, unsigned score) {
    unsigned word = (unsigned)__builtin_ctzll(b->top);
    unsigned s = word * 64 + (unsigned)__builtin_ctzll(b->bits[word]);
    if (score <= s) return -1;
    int i = b->tail[s];
    unlink_node(b, i);
    link_node(b, i, score);
    return i;
}

static int scan_replace(uint16_t *scores, uint64_t *age, unsigned N, unsigned score, uint64_t now) {
    int k = 0;
    for (unsigned i = 1; i < N; i++) {
        if (scores[i] < scores[k] || (scores[i] == scores[k] && age[i] > age[k])) k = (int)i;
    }
    if (score <= scores[k]) return -1;
    scores[k] = (uint16_t)score;
    age[k] = now;
    return k;
}

static void queue_audit(unsigned N, unsigned reps) {
    struct bucket *b = (struct bucket *)malloc(sizeof(*b));
    assert(b != NULL);
    uint16_t s[MAXN];
    uint64_t age[MAXN];
    uint64_t rng_init = 1730;
    bucket_init(b);
    for (unsigned i = 0; i < N; i++) {
        s[i] = (uint16_t)(xorshift64(&rng_init) % LEVELS);
        age[i] = i;
        link_node(b, (int)i, s[i]);
    }
    /* Verify step-by-step exact victim identity equivalence first */
    uint64_t rng = 20261215, check_b = 0, check_s = 0;
    for (unsigned step = 0; step < 2000; step++) {
        if ((step & 7U) == 0) {
            unsigned slot = (unsigned)(xorshift64(&rng) % N);
            unsigned ns_val = (unsigned)(xorshift64(&rng) % LEVELS);
            unlink_node(b, (int)slot);
            link_node(b, (int)slot, ns_val);
            s[slot] = (uint16_t)ns_val;
            age[slot] = N + step;
        }
        unsigned sc = (unsigned)(xorshift64(&rng) % LEVELS);
        int vb = bucket_replace(b, sc);
        int vs = scan_replace(s, age, N, sc, N + step);
        assert(vb == vs);
        check_b = check_b * 1315423911ULL + (uint64_t)(vb + 2);
        check_s = check_s * 1315423911ULL + (uint64_t)(vs + 2);
    }
    assert(check_b == check_s);

    /* Timing scan */
    rng = 99991;
    uint64_t t0 = now_ns();
    for (unsigned step = 0; step < reps; step++) {
        if ((step & 7U) == 0) {
            unsigned slot = (unsigned)(xorshift64(&rng) % N);
            unsigned ns_val = (unsigned)(xorshift64(&rng) % LEVELS);
            s[slot] = (uint16_t)ns_val;
            age[slot] = N + step;
        }
        unsigned sc = (unsigned)(xorshift64(&rng) % LEVELS);
        int vs = scan_replace(s, age, N, sc, N + step);
        check_s ^= (uint64_t)(vs + 2);
    }
    uint64_t dt_scan = now_ns() - t0;

    /* Timing bucket */
    rng_init = 1730;
    bucket_init(b);
    for (unsigned i = 0; i < N; i++) {
        link_node(b, (int)i, (unsigned)(xorshift64(&rng_init) % LEVELS));
    }
    rng = 99991;
    t0 = now_ns();
    for (unsigned step = 0; step < reps; step++) {
        if ((step & 7U) == 0) {
            unsigned slot = (unsigned)(xorshift64(&rng) % N);
            unsigned ns_val = (unsigned)(xorshift64(&rng) % LEVELS);
            unlink_node(b, (int)slot);
            link_node(b, (int)slot, ns_val);
        }
        unsigned sc = (unsigned)(xorshift64(&rng) % LEVELS);
        int vb = bucket_replace(b, sc);
        check_b ^= (uint64_t)(vb + 2);
    }
    uint64_t dt_bucket = now_ns() - t0;
    printf("queue_scaling N=%4u  scan=%8.2f ns/op  bucket=%6.2f ns/op  speedup=%6.2fx  parity=OK\n",
           N, (double)dt_scan / reps, (double)dt_bucket / reps,
           (double)dt_scan / (double)(dt_bucket ? dt_bucket : 1));
    free(b);
}

int main(int argc, char **argv) {
    const char *model_path = (argc > 1) ? argv[1] : "models/sen2fire-swir-bnn.bin";
    size_t reps = (argc > 2) ? (size_t)strtoull(argv[2], NULL, 10) : 20000;
    const size_t ntiles = 256;

    struct tile_bnn_native *m = tile_bnn_load(model_path, 0);
    if (!m) {
        fprintf(stderr, "Failed to load model: %s\n", model_path);
        return 1;
    }

    uint8_t *tiles = (uint8_t *)malloc(ntiles * 768);
    assert(tiles != NULL);
    uint64_t rng = 42424242ULL;
    for (size_t i = 0; i < ntiles * 768; i++) tiles[i] = (uint8_t)(xorshift64(&rng) & 0xFF);

    /* Warmup */
    float raw = 0.0f;
    uint16_t sc = 0;
    for (size_t i = 0; i < 500; i++) {
        assert(tile_bnn_infer(m, tiles + (i % ntiles) * 768, 768, &raw, &sc, NULL, NULL) == 0);
    }

    double checksum = 0.0;
    double mean_ns = tile_bnn_bench(m, tiles, ntiles, reps, &checksum);
    double mean_us = mean_ns / 1000.0;
    printf("model=%s kernel=%d reps=%zu mean_infer_cdf=%.3f us throughput=%.0f tiles/s checksum=%.3f\n",
           model_path, tile_bnn_kernel(m), reps, mean_us, 1e6 / mean_us, checksum);

    unsigned ns_list[] = {8, 16, 64, 128, 512, 1024, 4096};
    for (size_t i = 0; i < sizeof(ns_list) / sizeof(ns_list[0]); i++) {
        queue_audit(ns_list[i], 20000);
    }

    free(tiles);
    tile_bnn_free(m);
    return 0;
}
