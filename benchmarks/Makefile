CC       ?= gcc
LIB_DIR  = ..
INC_DIR  = ../include
DATA_DIR = data
BASE_DIR = baselines
TMO      ?= 30
SPLIT    ?= dev
WORKFLOW_OUT ?= ../build/benchmark-workflow
WORKFLOW_REPEATS ?= 2

.PHONY: all download bench eval-dev eval-heldout eval-blind eval-cktso workflow-cktso clean FORCE

all: bench

bench: bench_hyperlu bench_suitesparse bench_cktso bench_scaling

$(LIB_DIR)/build/libhyperlu.a: FORCE
	$(MAKE) -C $(LIB_DIR) build/libhyperlu.a

FORCE:

bench_hyperlu: bench_hyperlu.c mm_loader.h $(LIB_DIR)/build/libhyperlu.a
	$(CC) -O3 -I$(INC_DIR) $< $(LIB_DIR)/build/libhyperlu.a -o $@ -pthread -lm

bench_suitesparse: bench_suitesparse.c mm_loader.h
	$(CC) -O3 $< -o $@ -lklu -lumfpack -lamd -lcolamd -lbtf -lcholmod -lsuitesparseconfig -lblas -lm

bench_cktso: bench_cktso.c mm_loader.h cktso_loader.h
	$(CC) -O3 $< -o $@ -ldl -lm

bench_scaling: bench_scaling.c mm_loader.h $(LIB_DIR)/build/libhyperlu.a
	$(CC) -O3 -I$(INC_DIR) $< $(LIB_DIR)/build/libhyperlu.a -o $@ -pthread -lm

download:
	python3 download_suitesparse.py --split all --data-dir $(DATA_DIR)

define RUN_LIST
	@: > $(2)
	@while read -r name cat diff is_c path; do \
		[ -z "$$name" ] && continue; \
		tmp=$$(mktemp); \
		printf "%s %s %s %s %s\n" "$$name" "$$cat" "$$diff" "$$is_c" "$$path" > "$$tmp"; \
		line=$$(timeout $(TMO) $(1) "$$tmp" 2>/dev/null | grep "^CSV," | head -n 1 || true); \
		rm -f "$$tmp"; \
		if [ -n "$$line" ]; then echo "$$line" >> $(2); \
		else echo "CSV,$(3),$$name,$$cat,$$diff,$$is_c,0,0,TIMEOUT,-1,-1,-1,-1,-1,-1,0,0,1e9,0,TIMEOUT" >> $(2); fi; \
	done < $(4)
endef

comma := ,
SPLITS := dev heldout blind
EVAL_TARGETS := $(addprefix eval-,$(SPLITS))
NICSLU_INCLUDE ?=
PARDISO ?= 0
MKL_LIB_DIR ?= $(MKLROOT)/lib

.PHONY: workflow-all $(EVAL_TARGETS)
workflow-all: $(EVAL_TARGETS)

bench_pardiso: bench_pardiso.c mm_loader.h
	@test -n "$(MKLROOT)" || { echo "Set MKLROOT to the Intel oneMKL installation"; exit 2; }
	$(CC) -O3 -I"$(MKLROOT)/include" $< -o $@ -L"$(MKL_LIB_DIR)" -Wl,-rpath,"$(MKL_LIB_DIR)" -lmkl_rt -pthread -lm -ldl

bench_nicslu: bench_nicslu.c mm_loader.h
	@test -n "$(NICSLU_INCLUDE)" || { echo "Set NICSLU_INCLUDE to the external NICSLU header directory"; exit 2; }
	$(CC) -O3 -I"$(NICSLU_INCLUDE)" $< -o $@ -ldl -lm

$(EVAL_TARGETS): eval-%: bench_hyperlu bench_suitesparse $(if $(NICSLU_LIB),bench_nicslu) $(if $(CKTSO_LIB),bench_cktso) $(if $(filter 1,$(PARDISO)),bench_pardiso)
	@test -f $(DATA_DIR)/$*.list || python3 download_suitesparse.py --split $* --data-dir $(DATA_DIR)
	$(if $(NICSLU_LIB),./bench_nicslu NICSLU_202110 /dev/null "$(NICSLU_LIB)")
	$(if $(CKTSO_LIB),CKTSO_LIB="$(CKTSO_LIB)" ./bench_cktso CKTSO /dev/null)
	$(call RUN_LIST,./bench_hyperlu HyperLU,$(DATA_DIR)/hyperlu_$*.csv,HyperLU,$(DATA_DIR)/$*.list)
	$(call RUN_LIST,./bench_suitesparse KLU,$(DATA_DIR)/klu_$*.csv,KLU,$(DATA_DIR)/$*.list)
	$(call RUN_LIST,./bench_suitesparse UMFPACK,$(DATA_DIR)/umfpack_$*.csv,UMFPACK,$(DATA_DIR)/$*.list)
ifdef NICSLU_LIB
	$(call RUN_LIST,NICSLU_LIB="$(NICSLU_LIB)" ./bench_nicslu NICSLU_202110,$(DATA_DIR)/nicslu_$*.csv,NICSLU_202110,$(DATA_DIR)/$*.list)
endif
ifdef CKTSO_LIB
	$(call RUN_LIST,CKTSO_LIB="$(CKTSO_LIB)" ./bench_cktso CKTSO,$(DATA_DIR)/cktso_$*.csv,CKTSO,$(DATA_DIR)/$*.list)
endif
ifeq ($(PARDISO),1)
	./bench_pardiso /dev/null
	$(call RUN_LIST,./bench_pardiso,$(DATA_DIR)/pardiso_$*.csv,PARDISO,$(DATA_DIR)/$*.list)
endif
	@echo "NICSLU $(if $(NICSLU_LIB),live,saved CSV) | CKTSO $(if $(CKTSO_LIB),live,saved CSV)"
	python3 eval_compare.py --title "$* comparison" --hyperlu $(DATA_DIR)/hyperlu_$*.csv \
		--baselines "$(DATA_DIR)/klu_$*.csv,$(DATA_DIR)/umfpack_$*.csv,$(if $(NICSLU_LIB),$(DATA_DIR)/nicslu_$*.csv,$(BASE_DIR)/nicslu202110_$*.csv),$(if $(CKTSO_LIB),$(DATA_DIR)/cktso_$*.csv,$(BASE_DIR)/cktso_$*.csv)$(if $(filter 1,$(PARDISO)),$(comma)$(DATA_DIR)/pardiso_$*.csv)"

eval-scaling: bench_scaling
	@test -f $(DATA_DIR)/dev.list || python3 download_suitesparse.py --split dev --data-dir $(DATA_DIR)
	./bench_scaling $(DATA_DIR)/dev.list 1,2,3,4 > $(DATA_DIR)/scaling_dev.csv
	python3 eval_scaling.py $(DATA_DIR)/scaling_dev.csv

eval-cktso: bench_hyperlu bench_cktso
	@./bench_cktso CKTSO /dev/null
	@test -f $(DATA_DIR)/$(SPLIT).list || python3 download_suitesparse.py --split $(SPLIT) --data-dir $(DATA_DIR)
	$(call RUN_LIST,./bench_hyperlu HyperLU,$(DATA_DIR)/hyperlu_live_$(SPLIT).csv,HyperLU,$(DATA_DIR)/$(SPLIT).list)
	$(call RUN_LIST,./bench_cktso CKTSO,$(DATA_DIR)/cktso_live_$(SPLIT).csv,CKTSO,$(DATA_DIR)/$(SPLIT).list)
	python3 eval_compare.py --title "Live CKTSO comparison ($(SPLIT))" \
		--hyperlu $(DATA_DIR)/hyperlu_live_$(SPLIT).csv --baselines $(DATA_DIR)/cktso_live_$(SPLIT).csv

workflow-cktso: bench_hyperlu bench_cktso
	python3 bench_workflow.py $(DATA_DIR)/dev.list $(DATA_DIR)/heldout.list $(DATA_DIR)/blind.list \
		--output "$(WORKFLOW_OUT)" --repeats "$(WORKFLOW_REPEATS)" \
		$(if $(CKTSO_BASELINE),--baseline-csv "$(CKTSO_BASELINE)") \
		$(if $(HYPERLU_REFERENCE),--reference "$(HYPERLU_REFERENCE)")

clean:
	rm -f bench_pardiso bench_nicslu bench_hyperlu bench_suitesparse bench_cktso bench_scaling

WORKFLOW_DRIVER ?= ../build/bench_solver_workflow
BENCH_ARGS ?=
.PHONY: workflow-solve
workflow-solve: $(WORKFLOW_DRIVER)
	python3 solver_workflow.py --driver "$(WORKFLOW_DRIVER)" $(BENCH_ARGS)

$(WORKFLOW_DRIVER): bench_solver_workflow.c correction.h mm_loader.h cktso_loader.h $(LIB_DIR)/build/libhyperlu.a
	@mkdir -p $(dir $@)
	$(CC) -O3 -I$(INC_DIR) $< $(LIB_DIR)/build/libhyperlu.a -o $@ -pthread -ldl -lm

KLU_DRIVER ?= ../build/bench_klu_workflow
KLU_LIBS ?= -lklu -lamd -lcolamd -lbtf -lsuitesparseconfig
.PHONY: workflow-circuits
workflow-circuits: $(WORKFLOW_DRIVER) $(KLU_DRIVER)
	@test -n "$(CKTSO_LIB)" || (echo "Set CKTSO_LIB to the licensed shared library"; exit 2)
	@test -f "$(DATA_DIR)/circuits.list" || python3 download_suitesparse.py --split circuits --data-dir "$(DATA_DIR)"
	python3 solver_workflow.py --driver "$(WORKFLOW_DRIVER)" --klu-driver "$(KLU_DRIVER)" \
	    --cktso-lib "$(CKTSO_LIB)" --lists "$(DATA_DIR)/circuits.list" --threads 1 --trials 3 \
	    --updates 10 --timeout 300 --out "$(WORKFLOW_OUT)" $(BENCH_ARGS)

$(KLU_DRIVER): bench_klu_workflow.c mm_loader.h
	@mkdir -p $(dir $@)
	$(CC) -O3 $(KLU_CPPFLAGS) $< -o $@ $(KLU_LIBS) -lm

.PHONY: check-klu
check-klu: $(KLU_DRIVER)
	KLU_DRIVER="$(abspath $(KLU_DRIVER))" python3 ../tests/test_klu_worker.py
