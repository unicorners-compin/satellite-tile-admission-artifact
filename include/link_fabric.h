#ifndef LINK_FABRIC_H
#define LINK_FABRIC_H

#include <linux/types.h>

#ifndef LF_NODE_COUNT
#define LF_NODE_COUNT 12U
#endif
#define LF_FIRST_NODE 1U
#define LF_LAST_NODE (LF_FIRST_NODE + LF_NODE_COUNT - 1U)
#define LF_XSK_QUEUE_ID 0U

struct lf_link_key {
	__u32 source;
	__u32 destination;
};

static __inline int lf_node_valid(__u32 node)
{
	return node >= LF_FIRST_NODE && node <= LF_LAST_NODE;
}

static __inline int lf_node_mac_valid(const unsigned char *address)
{
	__u32 node = ((__u32)address[4] << 8) | address[5];

	return address[0] == 0x02U && address[1] == 0x00U &&
	       address[2] == 0x00U && address[3] == 0x02U &&
	       lf_node_valid(node);
}

static __inline __u32 lf_node_from_mac(const unsigned char *address)
{
	return ((__u32)address[4] << 8) | address[5];
}

static __inline int lf_l2_group_mac(const unsigned char *address)
{
	return (address[0] & 0x01U) != 0;
}

#endif
