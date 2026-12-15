#include <stdint.h>
#include <string.h>
#include "spp.h"
#include "tile_filter.h"

/* Rejection sampling avoids modulo bias. A zero seed is mapped to one. */
uint64_t tile_random_bounded(uint64_t *state, uint64_t bound)
{
 uint64_t cutoff = UINT64_MAX % bound, x;
 do {
  if (!*state) *state = 1;
  *state ^= *state << 13; *state ^= *state >> 7; *state ^= *state << 17;
  x = *state;
 } while (x <= cutoff);
 return (x - 1) % bound;
}

void tile_budget_offer(struct tile_budget *s, uint32_t bytes, uint16_t score)
{
 if (score > 1000) return;
 s->current[score] += bytes; s->current_bytes += bytes;
}

uint16_t tile_budget_step(struct tile_budget *s, uint64_t now,
 uint64_t rate, uint64_t queued)
{
 int periodic = s->initialized && now >= s->window_start_ns &&
  now - s->window_start_ns >= TILE_BANDIT_PERIOD_NS;
 if (s->initialized && !periodic && s->rate_bps == rate) return s->threshold;
 s->fresh_history = 0;
 if (periodic) {
  if (s->current_bytes) {
   memcpy(s->history, s->current, sizeof(s->history));
   s->history_bytes = s->current_bytes;
   s->history_start_ns = s->window_start_ns;
   s->history_end_ns = s->window_start_ns + TILE_BANDIT_PERIOD_NS;
   s->fresh_history = 1;
  }
  memset(s->current, 0, sizeof(s->current)); s->current_bytes = 0;
  s->window_start_ns += ((now - s->window_start_ns) / TILE_BANDIT_PERIOD_NS) * TILE_BANDIT_PERIOD_NS;
 }
 if (!s->initialized) s->window_start_ns = now;
 s->initialized = 1; s->rate_bps = rate;
 s->decision_queue_bytes = queued;
 uint64_t capacity = rate ? (uint64_t)((__uint128_t)rate * TILE_BANDIT_PERIOD_NS / 8000000000ULL) : UINT64_MAX;
 s->budget_bytes = capacity > queued ? capacity - queued : 0;
 uint64_t remaining = s->history_bytes;
 uint16_t threshold = 0;
 /* Preserve rate==0 as unlimited, including if a queue is still draining. */
 if (rate) while (remaining > s->budget_bytes && threshold <= 1000)
  remaining -= s->history[threshold++];
 s->threshold = threshold; s->updates++;
 return threshold;
}

static const uint16_t bandit_thresholds[TILE_BANDIT_ARMS] = {0, 3, 5, 8, 12, 20, 35, 60};

static uint64_t bandit_random(struct tile_bandit *s)
{
	if (!s->rng) s->rng = 1;
	s->rng ^= s->rng << 13;
	s->rng ^= s->rng >> 7;
	s->rng ^= s->rng << 17;
	return s->rng;
}

void tile_bandit_offer(struct tile_bandit *s, uint32_t bytes, uint16_t score)
{
	s->offered_value += (uint64_t)bytes * (1U + score);
	s->offered_packets++;
	s->offered_bytes += bytes;
}

void tile_bandit_serve(struct tile_bandit *s, uint32_t bytes, uint16_t score)
{
	s->served_value += (uint64_t)bytes * (1U + score);
	s->served_bytes += bytes;
}

uint16_t tile_bandit_step(struct tile_bandit *s, uint64_t now,
	uint64_t rate, uint64_t design_rate, uint64_t queued, uint64_t capacity)
{
	if (s->initialized && (now < s->started_ns || now - s->started_ns < TILE_BANDIT_PERIOD_NS))
		return s->threshold;
	double pressure = capacity ? (double)queued / capacity : 1.;
	if (pressure > 1.) pressure = 1.;
	if (s->initialized && s->offered_bytes && now > s->started_ns) {
		double observed = (double)s->offered_bytes * 8000000000. / (now - s->started_ns);
		s->offered_bps = s->offered_bps ? .5 * s->offered_bps + .5 * observed : observed;
	}
	if (s->initialized && (s->revision == 2 ? s->offered_packets != 0 :
		(s->offered_packets || s->served_value))) {
		double value = s->offered_value ? (double)s->served_value / s->offered_value : 1.;
		if (value > 1.) value = 1.;
		double overflow = s->offered_packets ? (double)s->overflow_packets / s->offered_packets : 0.;
		if (overflow > 1.) overflow = 1.;
		double bytes = s->offered_bytes ? (double)s->served_bytes / s->offered_bytes : 0.;
		if (bytes > 1.) bytes = 1.;
		s->last_value_fraction = value;
		s->last_byte_fraction = bytes;
		s->last_overflow_fraction = overflow;
		s->last_pressure = pressure;
		s->last_reward = value - .25 * pressure - .25 * overflow;
		if (s->revision == 2) s->last_reward -= .5 * bytes;
		s->reward_context = s->context;
		s->reward_arm = s->arm;
		double *q = &s->q[s->context][s->arm];
		*q += .2 * (s->last_reward - *q);
		s->visits[s->context][s->arm]++;
		s->updates++;
	}
	s->offered_value = s->served_value = s->offered_packets = s->overflow_packets = 0;
	unsigned load = (!rate || !design_rate || rate >= design_rate) ? 0 :
		((__uint128_t)rate * 2 >= design_rate ? 1 : 2);
	if (s->revision) {
		/* Estimate offered traffic BEFORE admission, not the admitted rate.
		 * No image label, receiving result or future capacity enters this state. */
		double offered = s->offered_bps ? s->offered_bps : (double)design_rate;
		double ratio = offered > 0. ? (double)rate / offered : 2.;
		load = !rate || ratio >= 1.2 ? 0 : ratio >= .8 ? 1 :
			ratio >= .5 ? 2 : ratio >= .2 ? 3 : 4;
	}
	s->offered_bytes = s->served_bytes = 0;
	unsigned queue = pressure < .25 ? 0 : (pressure < .75 ? 1 : 2);
	s->context = (uint8_t)(load * 3 + queue);
	unsigned arm = 0;
	/* Try unseen actions, then epsilon-greedy (epsilon=0.1). Constant-step
	 * updates track changing conditions; no bandit regret guarantee is claimed
	 * for a queue whose state persists across actions. */
	for (; arm < TILE_BANDIT_ARMS; arm++)
		if (!s->visits[s->context][arm]) break;
	if (arm == TILE_BANDIT_ARMS) {
		arm = 0;
		if (bandit_random(s) % 10 == 0) arm = bandit_random(s) % TILE_BANDIT_ARMS;
		else for (unsigned i = 1; i < TILE_BANDIT_ARMS; i++)
			if (s->q[s->context][i] > s->q[s->context][arm]) arm = i;
	}
	s->arm = (uint8_t)arm;
	s->threshold = bandit_thresholds[arm];
	s->started_ns = now;
	s->initialized = 1;
	return s->threshold;
}

uint16_t tile_filter_threshold(struct tile_filter_policy policy,
	uint64_t rate, uint64_t design_rate, uint64_t queued, uint64_t capacity)
{
	if (policy.mode == TILE_FILTER_OFF)
		return 0;
	if (policy.mode == TILE_FILTER_FIXED || policy.mode == TILE_FILTER_BANDIT ||
	    policy.mode == TILE_FILTER_BANDIT_V2 || policy.mode == TILE_FILTER_BANDIT_STATE)
		return policy.floor_milli;
	/* rate==0 is the inherited fabric's unlimited-rate convention. */
	uint16_t deficit = rate && design_rate && rate < design_rate ?
		(uint16_t)(((__uint128_t)(design_rate - rate) * SPP_SCORE_SCALE) / design_rate) : 0;
	uint16_t pressure = !capacity || queued >= capacity ? SPP_SCORE_SCALE :
		(uint16_t)(((__uint128_t)queued * SPP_SCORE_SCALE) / capacity);
	uint16_t local = deficit > pressure ? deficit : pressure;
	return local > policy.floor_milli ? local : policy.floor_milli;
}

static uint16_t read16(const uint8_t *p)
{
	return ((uint16_t)p[0] << 8) | p[1];
}

int tile_filter_packet(const void *frame, size_t length, struct spp_packet_view *view)
{
	const uint8_t *b = frame;
	size_t pos = 14, end = length;
	unsigned next = 41;
	if (!b || !view || length < 14 || read16(b + 12) != 0x86dd)
		return 0;
	/* Bounded walk: Ethernet/IPv6[/SRH/IPv6]/UDP. Fragmented and other
	 * extension-header traffic is deliberately transparent, never guessed. */
	for (unsigned depth = 0; depth < 8; depth++) {
		if (next == 41) {
			if (end - pos < 40 || b[pos] >> 4 != 6)
				return 0;
			size_t payload = read16(b + pos + 4);
			if (!payload || payload > end - pos - 40)
				return 0;
			end = pos + 40 + payload;
			next = b[pos + 6];
			pos += 40;
		} else if (next == 43) {
			if (end - pos < 8)
				return 0;
			size_t n = ((size_t)b[pos + 1] + 1) * 8;
			if (n > end - pos || b[pos + 2] != 4 ||
			    b[pos + 3] > b[pos + 4] ||
			    8U + ((size_t)b[pos + 4] + 1) * 16 > n)
				return 0;
			next = b[pos];
			pos += n;
		} else if (next == 17) {
			if (end - pos < 8 || read16(b + pos + 4) != end - pos)
				return 0;
			pos += 8;
			if (end - pos < 4 || memcmp(b + pos, "SPP1", 4))
				return 0;
			if (spp_parse_packet((void *)(b + pos), end - pos, view) != SPP_OK)
				return -1;
			return 1;
		} else {
			return 0;
		}
	}
	return 0;
}

int tile_filter_score(const void *frame, size_t length, uint16_t *score)
{
	struct spp_packet_view view;
	if (!score) return 0;
	int rc = tile_filter_packet(frame, length, &view);
	if (rc != 1) return rc;
	if (!view.metadata.has_importance ||
	    view.metadata.payload_format != SPP_PAYLOAD_PACKED_RGB24) return 0;
	*score = view.metadata.importance_milli;
	return 1;
}
