#ifndef TILE_FILTER_H
#define TILE_FILTER_H
#include <stddef.h>
#include <stdint.h>

enum tile_filter_mode { TILE_FILTER_OFF, TILE_FILTER_FIXED, TILE_FILTER_PRESSURE,
	TILE_FILTER_BANDIT, TILE_FILTER_BANDIT_V2, TILE_FILTER_BANDIT_STATE, TILE_FILTER_BUDGET };
#define TILE_BANDIT_CONTEXTS 15
#define TILE_BANDIT_ARMS 8
#define TILE_BANDIT_PERIOD_NS 100000000ULL
struct tile_bandit {
	double q[TILE_BANDIT_CONTEXTS][TILE_BANDIT_ARMS];
	uint32_t visits[TILE_BANDIT_CONTEXTS][TILE_BANDIT_ARMS];
	uint64_t rng, started_ns, updates;
	uint64_t offered_value, served_value, offered_packets, overflow_packets;
	uint64_t offered_bytes, served_bytes;
	double offered_bps, last_value_fraction, last_byte_fraction, last_overflow_fraction, last_pressure;
	uint8_t revision;
	double last_reward;
	uint16_t threshold;
	uint8_t context, arm, initialized, reward_context, reward_arm;
};
/* Lazy per-active-egress allocation in the worker. Histograms contain all
 * scored arrivals before admission; estimates never use future packets. */
struct tile_budget {
 uint64_t current[1001], history[1001];
 uint64_t window_start_ns, history_start_ns, history_end_ns;
 uint64_t history_bytes, current_bytes, rate_bps, updates, budget_bytes;
 uint64_t decision_queue_bytes;
 uint16_t threshold;
 uint8_t initialized, fresh_history;
};
uint16_t tile_budget_step(struct tile_budget *, uint64_t now_ns,
 uint64_t rate_bps, uint64_t queued_bytes);
void tile_budget_offer(struct tile_budget *, uint32_t bytes, uint16_t score);
uint64_t tile_random_bounded(uint64_t *state, uint64_t bound);
/* One independent state per directed egress; only observed local feedback. */
uint16_t tile_bandit_step(struct tile_bandit *state, uint64_t now_ns,
	uint64_t rate, uint64_t design_rate, uint64_t queued, uint64_t capacity);
void tile_bandit_offer(struct tile_bandit *state, uint32_t bytes, uint16_t score);
void tile_bandit_serve(struct tile_bandit *state, uint32_t bytes, uint16_t score);
struct tile_filter_policy {
	enum tile_filter_mode mode;
	uint16_t floor_milli;
};
/* Pure local baseline. No topology, receiver result, or future trace input. */
uint16_t tile_filter_threshold(struct tile_filter_policy policy,
	uint64_t rate, uint64_t design_rate, uint64_t queued, uint64_t capacity);
/* 1: valid scored SPP; 0: transparent/unsupported traffic; -1: malformed SPP. */
int tile_filter_score(const void *frame, size_t length, uint16_t *score);
struct spp_packet_view;
/* Same bounded IPv6/SRH walk, also accepts unscored SPP packets. */
int tile_filter_packet(const void *frame, size_t length, struct spp_packet_view *view);
#endif
