#include "node_tile_score.h"
#include "tile_filter.h"
#include "spp.h"
int node_tile_score_frame(const struct tile_bnn_native *model, uint64_t task,
                          const uint8_t *frame, uint32_t length, uint16_t *score)
{
    struct spp_packet_view view;
    int rc = tile_filter_packet(frame, length, &view);
    if (rc != 1) return rc;
    if (view.metadata.task_id != task || view.metadata.payload_format != SPP_PAYLOAD_PACKED_RGB24 ||
        view.metadata.tile_width != 16 || view.metadata.tile_height != 16) return 0;
    float raw;
    return tile_bnn_infer(model, view.payload, view.metadata.payload_length,
                          &raw, score, NULL, NULL) == 0 ? 1 : -1;
}
