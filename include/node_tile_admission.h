#ifndef NODE_TILE_ADMISSION_H
#define NODE_TILE_ADMISSION_H
#include <stdint.h>
struct nt_queue;
struct nt_packet;
struct nt_admission;
#define NT_ADMISSION_TICK_NS 50000000ULL
#define NT_ADMISSION_WINDOW_NS 1000000000ULL
/* C is bytes/s. The 20 buckets include ALL arrivals, not only admitted tiles. */
struct nt_admission_decision {
    uint64_t queue_bytes_before, effective_limit, rate_bps, revision;
    uint64_t offered_scored_bytes, offered_unknown_bytes;
    uint64_t controller_queue_bytes, controller_sample_ns;
    uint64_t budget_bytes_per_second, credit_before, credit_after;
    uint16_t threshold; /* 1001 means reject every scored packet. */
    uint32_t tie_ppm;
    uint8_t cold;
};
enum nt_admission_result { NT_ADMISSION_ALLOW=0, NT_ADMISSION_THRESHOLD=1,
    NT_ADMISSION_TIE=2, NT_ADMISSION_ERROR=-1 };
uint64_t nt_admission_limit(uint64_t physical_limit, uint64_t rate_bps);
void nt_admission_reconfigure(struct nt_queue *, uint64_t now);
/* Observe then decide; caller owns the packet and applies the returned action. */
int nt_admission_decide(struct nt_queue *, const struct nt_packet *, uint64_t now,
                        struct nt_admission_decision *);
void nt_admission_destroy(struct nt_queue *);
/* Optional local controller. Disabled by default; the automatic rule is unchanged.
 * All arrivals still enter the same histogram and every packet uses decide(). */
int nt_admission_control(struct nt_queue *, uint64_t now, int enabled,
                         uint16_t threshold, uint32_t tie_ppm);
int nt_admission_observe(struct nt_queue *, uint64_t now,
                         struct nt_admission_decision *, uint64_t histogram[1001]);
#endif
