#include <arpa/inet.h>
#include <endian.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "spp.h"

static uint64_t spread_u32(uint32_t value)
{
	uint64_t result = value;

	result = (result | result << 16) & UINT64_C(0x0000ffff0000ffff);
	result = (result | result << 8) & UINT64_C(0x00ff00ff00ff00ff);
	result = (result | result << 4) & UINT64_C(0x0f0f0f0f0f0f0f0f);
	result = (result | result << 2) & UINT64_C(0x3333333333333333);
	result = (result | result << 1) & UINT64_C(0x5555555555555555);
	return result;
}

static uint32_t compact_u64(uint64_t value)
{
	value &= UINT64_C(0x5555555555555555);
	value = (value | value >> 1) & UINT64_C(0x3333333333333333);
	value = (value | value >> 2) & UINT64_C(0x0f0f0f0f0f0f0f0f);
	value = (value | value >> 4) & UINT64_C(0x00ff00ff00ff00ff);
	value = (value | value >> 8) & UINT64_C(0x0000ffff0000ffff);
	value = (value | value >> 16) & UINT64_C(0x00000000ffffffff);
	return (uint32_t)value;
}

uint64_t spp_morton_encode_2d(uint32_t x, uint32_t y)
{
	return spread_u32(x) | spread_u32(y) << 1;
}

void spp_morton_decode_2d(uint64_t code, uint32_t *x, uint32_t *y)
{
	if (x)
		*x = compact_u64(code);
	if (y)
		*y = compact_u64(code >> 1);
}

static int validate_metadata(const struct spp_metadata *metadata)
{
	uint32_t expected_columns;
	uint32_t expected_rows;
	uint64_t expected_payload;

	if (!metadata)
		return SPP_ERROR_ARGUMENT;
	if (metadata->has_importance > 1 ||
	    metadata->importance_milli > SPP_SCORE_SCALE ||
	    (!metadata->has_importance && metadata->importance_milli))
		return SPP_ERROR_FORMAT;
	if (!metadata->task_id || !metadata->object_id)
		return SPP_ERROR_PROTOCOL;
	if (metadata->dimensions != SPP_DIMENSIONS_2D)
		return SPP_ERROR_FORMAT;
	if (!metadata->original_width || !metadata->original_height ||
	    metadata->original_width > SPP_MAX_DIMENSION ||
	    metadata->original_height > SPP_MAX_DIMENSION ||
	    !metadata->tile_width || !metadata->tile_height ||
	    !metadata->grid_columns || !metadata->grid_rows)
		return SPP_ERROR_GEOMETRY;

	expected_columns =
		(metadata->original_width + metadata->tile_width - 1U) /
		metadata->tile_width;
	expected_rows =
		(metadata->original_height + metadata->tile_height - 1U) /
		metadata->tile_height;
	if (metadata->grid_columns != expected_columns ||
	    metadata->grid_rows != expected_rows)
		return SPP_ERROR_GEOMETRY;
	if (metadata->tile_x >= metadata->grid_columns ||
	    metadata->tile_y >= metadata->grid_rows)
		return SPP_ERROR_COORDINATE;

	expected_payload = spp_payload_size(
		metadata->payload_format, metadata->tile_width,
		metadata->tile_height);
	if (!expected_payload || expected_payload > UINT16_MAX ||
	    metadata->payload_length != expected_payload)
		return SPP_ERROR_FORMAT;
	if (metadata->flags & ~SPP_FLAG_MASK)
		return SPP_ERROR_PROTOCOL;
	return SPP_OK;
}

size_t spp_payload_size(uint8_t payload_format, uint16_t tile_width,
			uint16_t tile_height)
{
	size_t pixels;

	switch (payload_format) {
	case SPP_PAYLOAD_PACKED_RGB24:
		if ((size_t)tile_width * tile_height > SIZE_MAX / 3U)
			return 0;
		return (size_t)tile_width * tile_height * 3U;
	case SPP_PAYLOAD_GRAY8:
		return (size_t)tile_width * tile_height;
	case SPP_PAYLOAD_EDGE1:
		pixels = (size_t)tile_width * tile_height;
		if (pixels > SIZE_MAX - 7U)
			return 0;
		return (pixels + 7U) / 8U;
	default:
		return 0;
	}
}

int spp_encode_header(struct spp_header *wire,
		      const struct spp_metadata *metadata)
{
	int status;

	if (!wire)
		return SPP_ERROR_ARGUMENT;
	status = validate_metadata(metadata);
	if (status != SPP_OK)
		return status;

	memset(wire, 0, sizeof(*wire));
	wire->magic = htonl(SPP_MAGIC);
	wire->version = metadata->has_importance ? SPP_SCORED_VERSION : SPP_VERSION;
	if (metadata->has_importance) {
		wire->reserved[0] = metadata->importance_milli >> 8;
		wire->reserved[1] = metadata->importance_milli & 255U;
	}
	wire->header_length = SPP_HEADER_SIZE;
	wire->dimensions = metadata->dimensions;
	wire->payload_format = metadata->payload_format;
	wire->flags = htons(metadata->flags);
	wire->payload_length = htons(metadata->payload_length);
	wire->task_id = htobe64(metadata->task_id);
	wire->object_id = htobe64(metadata->object_id);
	wire->tile_id =
		htobe64(spp_morton_encode_2d(metadata->tile_x,
					    metadata->tile_y));
	wire->original_width = htonl(metadata->original_width);
	wire->original_height = htonl(metadata->original_height);
	wire->tile_width = htons(metadata->tile_width);
	wire->tile_height = htons(metadata->tile_height);
	wire->grid_columns = htons(metadata->grid_columns);
	wire->grid_rows = htons(metadata->grid_rows);
	wire->object_epoch = htonl(metadata->object_epoch);
	return SPP_OK;
}

int spp_parse_packet(void *packet, size_t packet_length,
		     struct spp_packet_view *view)
{
	struct spp_header *wire = packet;
	struct spp_metadata metadata = {0};
	uint32_t tile_x;
	uint32_t tile_y;
	int status;

	if (!packet || !view)
		return SPP_ERROR_ARGUMENT;
	if (packet_length < sizeof(*wire))
		return SPP_ERROR_TRUNCATED;
	if (ntohl(wire->magic) != SPP_MAGIC ||
	    (wire->version != SPP_VERSION && wire->version != SPP_SCORED_VERSION) ||
	    wire->header_length != SPP_HEADER_SIZE)
		return SPP_ERROR_PROTOCOL;
	size_t reserved_offset = wire->version == SPP_SCORED_VERSION ? 2U : 0U;
	if (memcmp(wire->reserved + reserved_offset, (uint8_t[8]){0},
		   sizeof(wire->reserved) - reserved_offset))
		return SPP_ERROR_RESERVED;

	spp_morton_decode_2d(be64toh(wire->tile_id), &tile_x, &tile_y);
	if (tile_x > UINT16_MAX || tile_y > UINT16_MAX)
		return SPP_ERROR_COORDINATE;
	metadata.has_importance = wire->version == SPP_SCORED_VERSION;
	if (metadata.has_importance)
		metadata.importance_milli = ((uint16_t)wire->reserved[0] << 8) | wire->reserved[1];
	metadata.task_id = be64toh(wire->task_id);
	metadata.object_id = be64toh(wire->object_id);
	metadata.object_epoch = ntohl(wire->object_epoch);
	metadata.original_width = ntohl(wire->original_width);
	metadata.original_height = ntohl(wire->original_height);
	metadata.tile_x = (uint16_t)tile_x;
	metadata.tile_y = (uint16_t)tile_y;
	metadata.tile_width = ntohs(wire->tile_width);
	metadata.tile_height = ntohs(wire->tile_height);
	metadata.grid_columns = ntohs(wire->grid_columns);
	metadata.grid_rows = ntohs(wire->grid_rows);
	metadata.payload_length = ntohs(wire->payload_length);
	metadata.flags = ntohs(wire->flags);
	metadata.dimensions = wire->dimensions;
	metadata.payload_format = wire->payload_format;
	status = validate_metadata(&metadata);
	if (status != SPP_OK)
		return status;
	if (packet_length != sizeof(*wire) + metadata.payload_length)
		return SPP_ERROR_TRUNCATED;

	view->metadata = metadata;
	view->payload = (uint8_t *)packet + sizeof(*wire);
	view->packet_length = packet_length;
	return SPP_OK;
}

const char *spp_status_name(int status)
{
	switch (status) {
	case SPP_OK:
		return "ok";
	case SPP_ERROR_ARGUMENT:
		return "argument";
	case SPP_ERROR_TRUNCATED:
		return "truncated";
	case SPP_ERROR_PROTOCOL:
		return "protocol";
	case SPP_ERROR_FORMAT:
		return "format";
	case SPP_ERROR_GEOMETRY:
		return "geometry";
	case SPP_ERROR_COORDINATE:
		return "coordinate";
	case SPP_ERROR_RESERVED:
		return "reserved";
	default:
		return "unknown";
	}
}
