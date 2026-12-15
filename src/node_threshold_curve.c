#define _POSIX_C_SOURCE 200809L
#include "node_threshold_curve.h"
#include <math.h>
#include <time.h>

static const uint16_t arms[8] = {0, 500, 750, 850, 900, 950, 980, 1001};

int ntc_action(const double log_rates[4], const uint16_t thresholds[4], uint64_t rate)
{
    if (!rate) return -1;
    double x = log2((double)rate), tau;
    if (x <= log_rates[0]) tau = thresholds[0];
    else if (x >= log_rates[3]) tau = thresholds[3];
    else {
        unsigned j = 0;
        while (j < 2 && x > log_rates[j + 1]) ++j;
        double w = (x - log_rates[j]) / (log_rates[j + 1] - log_rates[j]);
        tau = thresholds[j] + w * ((double)thresholds[j + 1] - thresholds[j]);
    }
    int best = 0;
    for (int i = 1; i < 8; ++i)
        if (fabs(tau - arms[i]) < fabs(tau - arms[best])) best = i;
    return best;
}

double ntc_bench(const double log_rates[4], const uint16_t thresholds[4], uint64_t count)
{
    if (!count) return -1;
    struct timespec before, after;
    volatile int sink = 0;
    clock_gettime(CLOCK_MONOTONIC, &before);
    for (uint64_t j = 0; j < count; ++j)
        sink += ntc_action(log_rates, thresholds, 200000 + (j * 7919) % 3000000);
    clock_gettime(CLOCK_MONOTONIC, &after);
    (void)sink;
    return ((after.tv_sec - before.tv_sec) * 1e9 + after.tv_nsec - before.tv_nsec) / count;
}
