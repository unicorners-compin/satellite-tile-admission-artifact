#ifndef NODE_PERIOD_REPLAY_H
#define NODE_PERIOD_REPLAY_H
#include <stdint.h>
/* Single caller, singleton component. Options persist across resets.
 * queue override 0: historical one-second rate-sized queue.
 * Deadline dropping defaults OFF. reason 15 identifies a deadline purge.
 * pr_finish retains its nine-element statistics ABI for legacy callers;
 * pr_extra exports deadline_drops separately. */
void pr_queue_override(uint64_t bytes);
void pr_deadline_drop(int enabled);
void pr_packs_queues(unsigned count);
void pr_aifo_stride(unsigned stride);
void pr_extra(uint64_t *deadline_drops);
void pr_reset(unsigned objects,const uint64_t *starts,uint64_t rate,uint64_t seed,
              int mode,uint16_t fixed,const double *log_rates,const uint16_t *thresholds);
void pr_physical(uint64_t time,uint64_t rate);
void pr_control(uint64_t time);
void pr_control_observation(uint64_t time,uint64_t observed_rate);
void pr_control_mix(uint64_t time,double weight);
void pr_control_state(double *values);
void pr_offer(unsigned object,unsigned tile,uint16_t score,uint64_t ready);
void pr_observe(uint64_t time,uint64_t *values);
void pr_finish(uint64_t time,uint8_t *mask,uint64_t *rx,uint64_t *wait,
               uint8_t *reason,uint64_t *stats,double *pressure);
void pr_run(unsigned count,const uint64_t *ready,const uint16_t *scores,
            unsigned physical_count,const uint64_t *physical_times,const uint64_t *rates,
            unsigned control_count,const uint64_t *control_times,const uint64_t *observations);
#endif
