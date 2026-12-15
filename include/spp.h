#ifndef SPP_H
#define SPP_H

#include <stddef.h>
#include <stdint.h>

#define SPP_MAGIC 0x53505031U
#define SPP_VERSION 1U
#define SPP_SCORED_VERSION 2U
#define SPP_SCORE_SCALE 1000U
#define SPP_HEADER_SIZE 64U
#define SPP_DIMENSIONS_2D 2U
#define SPP_PAYLOAD_PACKED_RGB24 1U
#define SPP_PAYLOAD_GRAY8 2U
#define SPP_PAYLOAD_EDGE1 3U
#define SPP_MAX_DIMENSION 16384U

#define SPP_FLAG_BOUNDARY_TILE (1U << 0)
#define SPP_FLAG_PADDED_TILE (1U << 1)
#define SPP_FLAG_LAST_TILE (1U << 2)
#define SPP_FLAG_MASK \
	(SPP_FLAG_BOUNDARY_TILE | SPP_FLAG_PADDED_TILE | SPP_FLAG_LAST_TILE)

struct spp_header {
	uint32_t magic;
	uint8_t version;
	uint8_t header_length;
	uint8_t dimensions;
	uint8_t payload_format;
	uint16_t flags;
	uint16_t payload_length;
	uint64_t task_id;
	uint64_t object_id;
	uint64_t tile_id;
	uint32_t original_width;
	uint32_t original_height;
	uint16_t tile_width;
	uint16_t tile_height;
	uint16_t grid_columns;
	uint16_t grid_rows;
	uint32_t object_epoch;
	uint8_t reserved[8];
} __attribute__((packed));

_Static_assert(offsetof(struct spp_header, magic) == 0, "SPP magic offset");
_Static_assert(offsetof(struct spp_header, task_id) == 12, "SPP task offset");
_Static_assert(offsetof(struct spp_header, object_id) == 20, "SPP object offset");
_Static_assert(offsetof(struct spp_header, tile_id) == 28, "SPP Tile offset");
_Static_assert(offsetof(struct spp_header, original_width) == 36, "SPP geometry offset");
_Static_assert(offsetof(struct spp_header, object_epoch) == 52, "SPP epoch offset");
_Static_assert(offsetof(struct spp_header, reserved) == 56, "SPP reserved offset");
_Static_assert(sizeof(struct spp_header) == SPP_HEADER_SIZE,
	       "SPP v1 header must be exactly 64 bytes");

struct spp_metadata {
	/* v2: source task-value score; v1 remains unscored. */
	uint16_t importance_milli;
	uint8_t has_importance;
	uint64_t task_id;
	uint64_t object_id;
	uint32_t object_epoch;
	uint32_t original_width;
	uint32_t original_height;
	uint16_t tile_x;
	uint16_t tile_y;
	uint16_t tile_width;
	uint16_t tile_height;
	uint16_t grid_columns;
	uint16_t grid_rows;
	uint16_t payload_length;
	uint16_t flags;
	uint8_t dimensions;
	uint8_t payload_format;
};

struct spp_packet_view {
	struct spp_metadata metadata;
	uint8_t *payload;
	size_t packet_length;
};

enum spp_status {
	SPP_OK = 0,
	SPP_ERROR_ARGUMENT = -1,
	SPP_ERROR_TRUNCATED = -2,
	SPP_ERROR_PROTOCOL = -3,
	SPP_ERROR_FORMAT = -4,
	SPP_ERROR_GEOMETRY = -5,
	SPP_ERROR_COORDINATE = -6,
	SPP_ERROR_RESERVED = -7,
};

uint64_t spp_morton_encode_2d(uint32_t x, uint32_t y);
void spp_morton_decode_2d(uint64_t code, uint32_t *x, uint32_t *y);
int spp_encode_header(struct spp_header *wire,
		      const struct spp_metadata *metadata);
int spp_parse_packet(void *packet, size_t packet_length,
		     struct spp_packet_view *view);
size_t spp_payload_size(uint8_t payload_format, uint16_t tile_width,
			uint16_t tile_height);
const char *spp_status_name(int status);

#endif
