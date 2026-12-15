#ifndef NODE_TILE_QUEUE_H
#define NODE_TILE_QUEUE_H
#include <stdint.h>
#include "node_link_state.h"
#include "node_tile_trace.h"
#include "node_tile_admission.h"
#define NT_FRAME_SIZE 2048U
struct nt_packet {
    struct nt_packet *next;
    uint32_t length;
    uint16_t score;
    uint8_t scored;
    uint64_t capacity_key; /* Score-independent draw, assigned before gating. */
    struct nt_trace_event trace; /* Passive identity only; never used by admission/service. */
    uint8_t data[NT_FRAME_SIZE];
};
struct nt_queue {
    struct nt_packet *head, *tail;
    uint64_t bytes, count, limit, high_water;
    uint64_t evictions, incoming_drops, connectivity_drops, resize_drops;
    uint64_t rate_bps, burst_bytes, updated_ns;
    long double tokens;
    void (*observe)(void *, struct nt_queue *, struct nt_packet *, enum nt_reason);
    void *observer;
    uint16_t next_hop;
    int admission_enabled;
    uint8_t admission_trigger_cold;
    uint64_t physical_limit;
    struct nt_admission *admission;
    int random_capacity;
    uint64_t rng_state, victim_rng_state, random_evictions;
};
/* Ownership always transfers to the queue, including rejection/free. */
int nt_offer(struct nt_queue *, struct nt_packet *, int protect);
struct nt_packet *nt_pop(struct nt_queue *);
void nt_clear(struct nt_queue *);
void nt_clear_reason(struct nt_queue *, enum nt_reason);
void nt_configure(struct nt_queue *, struct node_link_fact, uint64_t now);
int nt_can_send(struct nt_queue *, uint64_t now);
void nt_sent(struct nt_queue *, uint32_t length);
uint64_t nt_capacity_draw(struct nt_queue *);
#endif
