#ifndef IMAGE_TILE_H
#define IMAGE_TILE_H

#include <stdint.h>

#define IMAGE_TILE_MAGIC 0x54494c45U
#define IMAGE_TILE_VERSION 1U
#define IMAGE_TILE_PIXEL_FORMAT_PLANAR_RGB8 1U
#define IMAGE_TILE_EDGE 32U
#define IMAGE_TILE_PAYLOAD_SIZE (IMAGE_TILE_EDGE * IMAGE_TILE_EDGE)
#define IMAGE_TILE_PLANE_COUNT 3U
#define IMAGE_TILE_DEFAULT_PORT 41004U
#define IMAGE_TILE_MAX_DIMENSION 16384U

/*
 * Tile Format v2: one 16x16 packed RGB24 spatial Tile per UDP datagram.
 * The complete RGB information required by a per-Tile operator is present in
 * one packet. Format v1 above remains unchanged and supported.
 */
#define IMAGE_TILE_V2_VERSION 2U
#define IMAGE_TILE_V2_PIXEL_FORMAT_PACKED_RGB24 2U
#define IMAGE_TILE_V2_EDGE 16U
#define IMAGE_TILE_V2_BYTES_PER_PIXEL 3U
#define IMAGE_TILE_V2_PAYLOAD_SIZE \
	(IMAGE_TILE_V2_EDGE * IMAGE_TILE_V2_EDGE * \
	 IMAGE_TILE_V2_BYTES_PER_PIXEL)
#define IMAGE_TILE_V2_DEFAULT_PORT 41005U

/*
 * Application payload carried by UDP/IPv6. The Linux kernel remains
 * responsible for IPv6, SRH, and the installed SR Policy.
 *
 * All multi-byte fields use network byte order. The 1024-byte image-domain
 * Cache Tile follows this header and is not part of the header size.
 */
struct image_tile_header {
	uint32_t magic;
	uint8_t version;
	uint8_t pixel_format;
	uint16_t header_length;
	uint64_t task_id;
	uint64_t image_id;
	uint32_t original_width;
	uint32_t original_height;
	uint32_t padded_width;
	uint32_t padded_height;
	uint16_t tile_x;
	uint16_t tile_y;
	uint16_t tile_columns;
	uint16_t tile_rows;
	uint8_t plane_id;
	uint8_t flags;
	uint16_t payload_length;
	uint32_t macro_tile_id;
	uint32_t tile_id;
	uint32_t reserved;
} __attribute__((packed));

_Static_assert(sizeof(struct image_tile_header) == 64,
	       "image Tile header must be exactly 64 bytes");

struct image_tile_header_v2 {
	uint32_t magic;
	uint8_t version;
	uint8_t pixel_format;
	uint16_t header_length;
	uint64_t task_id;
	uint64_t image_id;
	uint32_t original_width;
	uint32_t original_height;
	uint32_t padded_width;
	uint32_t padded_height;
	uint16_t tile_x;
	uint16_t tile_y;
	uint16_t tile_width;
	uint16_t tile_height;
	uint16_t tile_columns;
	uint16_t tile_rows;
	uint16_t payload_length;
	uint16_t flags;
	uint32_t tile_id;
	uint32_t reserved;
} __attribute__((packed));

_Static_assert(sizeof(struct image_tile_header_v2) == 64,
	       "image Tile v2 header must be exactly 64 bytes");

#endif
