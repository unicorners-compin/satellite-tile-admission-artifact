#ifndef NODE_LINK_STATE_H
#define NODE_LINK_STATE_H
#include <stdatomic.h>
#include <stdint.h>
#include "link_fabric.h"

/* Linux, same-host shared-memory ABI. One host writer; read-only node mapping.
 * Only CURRENT outgoing physical facts, never routes, future slots or scores.
 * Sequentially consistent atomic words make a bounded seqlock read race-free. */
#define NODE_LINK_ABI 1U
#define NODE_LINK_LEASE_NS 1000000000ULL
struct node_link_fact { uint64_t connected, rate_bps, burst_bytes, queue_bytes; };
struct node_link_atomic {
    _Atomic uint64_t connected, rate_bps, burst_bytes, queue_bytes;
};
struct node_link_state {
    _Atomic uint64_t sequence, heartbeat_ns, generation;
    uint32_t abi, source, destinations, reserved;
    struct node_link_atomic links[LF_LAST_NODE + 1U];
};
struct node_link_state *node_link_open(const char *path, unsigned node, int writer);
void node_link_close(struct node_link_state *state);
void node_link_publish(struct node_link_state *, const struct node_link_fact *,
                       uint64_t generation, uint64_t now);
int node_link_read(const struct node_link_state *, struct node_link_fact *,
                   uint64_t *generation, uint64_t now);
#endif
