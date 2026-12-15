#ifndef TILE_BNN_NATIVE_H
#define TILE_BNN_NATIVE_H
#include <stddef.h>
#include <stdint.h>
/* Frozen 9->16->16 binary convolution scorer; one RGB24 tile per call.
 * kernel: 0 auto, 1 POPCNT, 2 AVX512 VPOPCNTDQ. No allocation in inference. */
struct tile_bnn_native;
struct tile_bnn_native *tile_bnn_load(const char *path, int kernel);
void tile_bnn_free(struct tile_bnn_native *m);
int tile_bnn_kernel(const struct tile_bnn_native *m);
int tile_bnn_infer(const struct tile_bnn_native *m, const uint8_t *rgb,
                   size_t len, float *raw, uint16_t *score,
                   uint16_t *hidden1, uint16_t *hidden2);
/* Repeated batch-one calls, native loop timing; checksum prevents dead-code removal. */
double tile_bnn_bench(const struct tile_bnn_native *m, const uint8_t *tiles,
                      size_t count, size_t repetitions, double *checksum);
#endif
