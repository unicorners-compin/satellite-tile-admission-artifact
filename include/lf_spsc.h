#ifndef LF_SPSC_H
#define LF_SPSC_H

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

struct lf_spsc_ring {
	void **entries;
	size_t capacity;
	size_t mask;
	_Atomic uint64_t producer;
	_Atomic uint64_t consumer;
	_Atomic uint64_t high_water;
	_Atomic uint64_t drops;
};

int lf_spsc_init(struct lf_spsc_ring *ring, size_t capacity);
void lf_spsc_destroy(struct lf_spsc_ring *ring);
int lf_spsc_push(struct lf_spsc_ring *ring, void *entry);
void *lf_spsc_pop(struct lf_spsc_ring *ring);
uint64_t lf_spsc_count(const struct lf_spsc_ring *ring);

#endif
