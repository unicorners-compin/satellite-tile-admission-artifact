#ifndef NODE_TILE_TRACE_H
#define NODE_TILE_TRACE_H
#include <stdint.h>
enum nt_reason { NT_ARRIVE=1, NT_ADMIT, NT_TX_SUBMIT, NT_EVICT, NT_REJECT,
    NT_LINK_PURGE, NT_LINK_REJECT, NT_STATE_PURGE, NT_RESIZE, NT_STOP_PENDING,
    NT_INVALID, NT_THRESHOLD_DROP, NT_TIE_DROP, NT_RANDOM_EVICT };
struct nt_trace_event {
    uint64_t monotonic_ns, packet_id, task_id, object_id, enqueued_ns;
    uint64_t queue_bytes, queue_count, generation;
    uint32_t object_epoch, length;
    uint16_t tile_x, tile_y, next_hop, score;
    uint64_t decision_queue_bytes, effective_queue_limit, rate_bps, admission_revision;
    uint64_t offered_scored_bytes, offered_unknown_bytes, budget_bytes_per_second;
    uint64_t controller_queue_bytes, controller_sample_ns;
    uint64_t tie_credit_before, tie_credit_after;
    uint32_t tie_ppm;
    uint16_t threshold;
    uint8_t decision_valid, cold, trigger_cold;
    uint8_t known, scored, reason, direction; /* direction 0: wire->Linux, 1: Linux->wire */
};
struct nt_trace;
/* One producer, one background writer. emit never waits for storage. */
struct nt_trace *nt_trace_open(const char *path, const char *run_id, unsigned node, unsigned capacity);
void nt_trace_emit(struct nt_trace *, const struct nt_trace_event *);
void nt_trace_close(struct nt_trace *);
#endif
