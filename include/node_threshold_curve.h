#ifndef NODE_THRESHOLD_CURVE_H
#define NODE_THRESHOLD_CURVE_H
#include <stdint.h>
/* Local control-plane inference only. Packet score/threshold checks stay separate. */
int ntc_action(const double log_rates[4], const uint16_t thresholds[4], uint64_t rate);
double ntc_bench(const double log_rates[4], const uint16_t thresholds[4], uint64_t count);
#endif
