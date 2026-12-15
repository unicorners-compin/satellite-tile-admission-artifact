#ifndef NODE_TILE_SCORE_H
#define NODE_TILE_SCORE_H
#include "tile_bnn_native.h"
int node_tile_score_frame(const struct tile_bnn_native *, uint64_t task,
                          const uint8_t *, uint32_t length, uint16_t *score);
#endif
