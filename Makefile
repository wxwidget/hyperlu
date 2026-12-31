CC       ?= gcc
CXX      ?= g++
INC      ?= -Iinclude -I.
CFLAGS   ?= -O3 -Wall -Wextra -Wno-unused-parameter -fPIC -std=gnu11
OPT_FMA  ?= -mfma -mavx2
LDFLAGS  ?= -pthread -lm

SRCS = hyperlu_util.c \
       hyperlu_particle.c \
       hyperlu_discover.c \
       hyperlu_reduce.c \
       hyperlu_analyze.c \
       hyperlu_order.c \
       hyperlu_nd.c \
       hyperlu_symbolic.c \
       hyperlu_schur.c \
       hyperlu_factor_real.c \
       hyperlu_factor_complex.c \
       hyperlu_mf_real.c \
       hyperlu_mf_complex.c \
       hyperlu_mf_real_ext.c \
       hyperlu_parallel.c \
       hyperlu_solve.c \
       hyperlu_vtable.c \
       hyperlu_api.c

BUILD   = build
OBJS32  = $(patsubst %.c,$(BUILD)/obj32/%.o,$(SRCS))
OBJS64  = $(patsubst %.c,$(BUILD)/obj64/%.o,$(SRCS))
OBJSNF  = $(patsubst %.c,$(BUILD)/objnf/%.o,$(SRCS))

DEMO_DIR = demo

.PHONY: all libs demos test int64 nofma clean

all: libs demos

libs: $(BUILD)/libhyperlu.a $(BUILD)/libhyperlu.so

nofma: $(BUILD)/libhyperlu_nofma.so

int64: $(BUILD)/libhyperlu_i64.a $(BUILD)/libhyperlu_i64.so

$(BUILD)/obj32/hyperlu_particle.o $(BUILD)/obj64/hyperlu_particle.o $(BUILD)/objnf/hyperlu_particle.o: include/hyperlu_particle.h

$(BUILD)/obj32/%.o: %.c hyperlu_internal.h include/hyperlu.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OPT_FMA) $(INC) -c $< -o $@

$(BUILD)/obj64/%.o: %.c hyperlu_internal.h include/hyperlu.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(OPT_FMA) -D__HYPERLU_INT64 $(INC) -c $< -o $@

$(BUILD)/objnf/%.o: %.c hyperlu_internal.h include/hyperlu.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INC) -c $< -o $@

$(BUILD)/libhyperlu.a: $(OBJS32)
	@mkdir -p $(BUILD)
	ar rcs $@ $^

$(BUILD)/libhyperlu.so: $(OBJS32)
	@mkdir -p $(BUILD)
	$(CC) -shared -o $@ $^ $(LDFLAGS)

$(BUILD)/libhyperlu_nofma.so: $(OBJSNF)
	@mkdir -p $(BUILD)
	$(CC) -shared -o $@ $^ $(LDFLAGS)

$(BUILD)/libhyperlu_i64.a: $(OBJS64)
	@mkdir -p $(BUILD)
	ar rcs $@ $^

$(BUILD)/libhyperlu_i64.so: $(OBJS64)
	@mkdir -p $(BUILD)
	$(CC) -shared -o $@ $^ $(LDFLAGS)

demos: $(BUILD)/libhyperlu.so
	@mkdir -p $(BUILD)
	$(CC)  -O3 $(DEMO_DIR)/demo_real.c    -o $(BUILD)/demo_real    -Iinclude -L$(BUILD) -lhyperlu -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)
	$(CC)  -O3 $(DEMO_DIR)/demo_complex.c -o $(BUILD)/demo_complex -Iinclude -L$(BUILD) -lhyperlu -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)
	$(CC)  -O3 $(DEMO_DIR)/demo.c         -o $(BUILD)/demo         -Iinclude -L$(BUILD) -lhyperlu -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)
	$(CXX) -O3 $(DEMO_DIR)/demo.cpp       -o $(BUILD)/demo_cpp     -Iinclude -L$(BUILD) -lhyperlu -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)
	$(CXX) -O3 $(DEMO_DIR)/demo2.cpp      -o $(BUILD)/demo2_cpp    -Iinclude -L$(BUILD) -lhyperlu -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)

test: demos
	cp -f $(DEMO_DIR)/add20.mtx $(DEMO_DIR)/add20_b.mtx $(BUILD)/
	@echo "=== demo_real ===" && (cd $(BUILD) && ./demo_real)
	@echo "=== demo_complex ===" && (cd $(BUILD) && ./demo_complex)
	@echo "=== demo (C) ===" && (cd $(BUILD) && ./demo)
	@echo "=== demo_cpp (C++ wrapper) ===" && (cd $(BUILD) && ./demo_cpp)
	@echo "=== demo2_cpp (native C++ IHyperLU vtable) ===" && (cd $(BUILD) && ./demo2_cpp)

clean:
	rm -rf $(BUILD)
	$(MAKE) -C benchmarks clean || true

.PHONY: check check-int64 docs
test: check

# This white-box test includes the kernel source. Match the library ISA
# so AVX-512 dispatch is exercised on capable hosts.
$(BUILD)/test-front_replay $(BUILD)/test-front_replay-i64: hyperlu_mf_real.c hyperlu_mf_real_ext.c
$(BUILD)/test-front_replay $(BUILD)/test-front_replay-i64: private CFLAGS += $(OPT_FMA) -Wno-unused-function

$(BUILD)/test-mf_stack $(BUILD)/test-mf_stack-i64: private CFLAGS += $(OPT_FMA)
$(BUILD)/test-mf_stack $(BUILD)/test-mf_stack-i64: hyperlu_mf_real.c

$(BUILD)/test-order_screen $(BUILD)/test-order_screen-i64: hyperlu_analyze.c
$(BUILD)/test-order_screen $(BUILD)/test-order_screen-i64: CFLAGS += -Wno-unused-function

$(BUILD)/test-correction: benchmarks/correction.h benchmarks/mm_loader.h
$(BUILD)/test-correction: CFLAGS += -Wno-unused-function

check: $(BUILD)/test-fork $(BUILD)/test-step_scale $(BUILD)/test-front_replay $(BUILD)/test-order_screen $(BUILD)/test-dfn $(BUILD)/test-particle $(BUILD)/test-unit $(BUILD)/test-regression $(BUILD)/test-correction $(BUILD)/test-mf_stack
	$(BUILD)/test-fork
	$(BUILD)/test-step_scale
	$(BUILD)/test-front_replay
	$(BUILD)/test-order_screen
	$(BUILD)/test-dfn
	$(BUILD)/test-particle
	$(BUILD)/test-mf_stack
	$(BUILD)/test-correction
	$(BUILD)/test-unit
	$(BUILD)/test-regression
	python3 -m unittest discover -s tests -p 'test_*.py'

check-int64: $(BUILD)/test-fork-i64 $(BUILD)/test-step_scale-i64 $(BUILD)/test-front_replay-i64 $(BUILD)/test-order_screen-i64 $(BUILD)/test-particle-i64 $(BUILD)/test-unit-i64 $(BUILD)/test-regression-i64 $(BUILD)/test-mf_stack-i64
	$(BUILD)/test-fork-i64
	$(BUILD)/test-step_scale-i64
	$(BUILD)/test-front_replay-i64
	$(BUILD)/test-order_screen-i64
	$(BUILD)/test-particle-i64
	$(BUILD)/test-mf_stack-i64
	$(BUILD)/test-unit-i64
	$(BUILD)/test-regression-i64

$(BUILD)/test-%: tests/%.c tests/test_common.h $(BUILD)/libhyperlu.a
	$(CC) $(CFLAGS) $(INC) $< $(BUILD)/libhyperlu.a $(LDFLAGS) -o $@

$(BUILD)/test-%-i64: tests/%.c tests/test_common.h $(BUILD)/libhyperlu_i64.a
	$(CC) $(CFLAGS) $(INC) -D__HYPERLU_INT64 $< $(BUILD)/libhyperlu_i64.a $(LDFLAGS) -o $@

docs:
	doxygen docs/Doxyfile

$(BUILD)/test-dfn: tests/dfn.cpp include/hyperlu_dfn.hpp benchmarks/dfn_full.hpp
	@mkdir -p $(BUILD)
	$(CXX) -std=c++20 -Wall -Wextra -O3 $(INC) $< -o $@

# Apply the shared style to new modules without rewriting historical kernels.
CLANG_FORMAT ?= clang-format
STYLE_FILES = tests/fork.c tests/step_scale.c tests/front_replay.c tests/order_screen.c benchmarks/bench_klu_workflow.c \
              hyperlu_particle.c include/hyperlu_particle.h benchmarks/bench_particle.c tests/particle.c \
              include/hyperlu_dfn.hpp benchmarks/bench_dfn.cpp benchmarks/dfn_full.hpp tests/dfn.cpp
.PHONY: check-format
check-format:
	$(CLANG_FORMAT) --dry-run --Werror $(STYLE_FILES)
