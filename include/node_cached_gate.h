#ifndef NODE_CACHED_GATE_H
#define NODE_CACHED_GATE_H
#include <stdint.h>
/* Single queue owner: control publishes, packets only read. No future facts. */
struct nt_cached_gate {
    double log_rates[4];
    uint16_t thresholds[4], threshold;
    uint64_t period_ns, next_ns, revision, published_ns, updates, skipped_ticks;
};
int nt_gate_load(struct nt_cached_gate *, const char *path, uint64_t period_ns);
void nt_gate_start(struct nt_cached_gate *, uint64_t now, uint64_t current_rate);
int nt_gate_tick(struct nt_cached_gate *, uint64_t now, uint64_t current_rate);
int nt_gate_allows(const struct nt_cached_gate *, int scored, uint16_t score);
#endif
