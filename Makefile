CC ?= gcc
CFLAGS ?= -std=gnu11 -O3 -Wall -Wextra -Werror -ffp-contract=off -Iinclude -DLF_NODE_COUNT=12
LDFLAGS ?= -lm

REPLAY_SRCS = src/node_period_replay.c src/node_tile_queue.c src/node_tile_admission.c \
              src/node_cached_gate.c src/node_threshold_curve.c
BENCH_SRCS  = bench/bench_bnn_and_bucket.c src/tile_bnn_native.c src/node_tile_score.c \
              src/tile_filter.c src/spp.c $(REPLAY_SRCS)

.PHONY: all test bench clean

all: build/node_period_replay.so build/node_period_replay_selftest build/bench_bnn_and_bucket

build:
	mkdir -p build

build/node_period_replay.so: $(REPLAY_SRCS) | build
	$(CC) $(CFLAGS) -shared -fPIC $(REPLAY_SRCS) -o $@ $(LDFLAGS)

build/node_period_replay_selftest: src/node_period_replay_selftest.c $(REPLAY_SRCS) | build
	$(CC) $(CFLAGS) src/node_period_replay_selftest.c $(REPLAY_SRCS) -o $@ $(LDFLAGS)

build/bench_bnn_and_bucket: $(BENCH_SRCS) | build
	$(CC) $(CFLAGS) $(BENCH_SRCS) -o $@ $(LDFLAGS)

test: build/node_period_replay_selftest build/bench_bnn_and_bucket
	./build/node_period_replay_selftest
	./build/bench_bnn_and_bucket models/sen2fire-swir-bnn.bin 5000
	./build/bench_bnn_and_bucket models/visible-staged22-bnn.bin 5000
	./build/bench_bnn_and_bucket models/masked-paired-bnn.bin 5000
	(cd models && sha256sum -c SHA256SUMS)

bench: build/bench_bnn_and_bucket
	./build/bench_bnn_and_bucket models/sen2fire-swir-bnn.bin 50000

clean:
	rm -rf build
