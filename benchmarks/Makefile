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

bench_cktso: bench_cktso.c mm_loader.h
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

eval-dev: bench
	@test -f $(DATA_DIR)/dev.list || python3 download_suitesparse.py --split dev --data-dir $(DATA_DIR)
	$(call RUN_LIST,./bench_hyperlu HyperLU,$(DATA_DIR)/hyperlu_dev.csv,HyperLU,$(DATA_DIR)/dev.list)
	$(call RUN_LIST,./bench_suitesparse KLU,$(DATA_DIR)/klu_dev.csv,KLU,$(DATA_DIR)/dev.list)
	$(call RUN_LIST,./bench_suitesparse UMFPACK,$(DATA_DIR)/umfpack_dev.csv,UMFPACK,$(DATA_DIR)/dev.list)
	python3 eval_compare.py --title "DEV (21 matrices)" --hyperlu $(DATA_DIR)/hyperlu_dev.csv \
		--baselines $(DATA_DIR)/klu_dev.csv,$(DATA_DIR)/umfpack_dev.csv,$(BASE_DIR)/cktso_dev.csv

eval-heldout: bench
	@test -f $(DATA_DIR)/heldout.list || python3 download_suitesparse.py --split heldout --data-dir $(DATA_DIR)
	$(call RUN_LIST,./bench_hyperlu HyperLU,$(DATA_DIR)/hyperlu_heldout.csv,HyperLU,$(DATA_DIR)/heldout.list)
	$(call RUN_LIST,./bench_suitesparse KLU,$(DATA_DIR)/klu_heldout.csv,KLU,$(DATA_DIR)/heldout.list)
	$(call RUN_LIST,./bench_suitesparse UMFPACK,$(DATA_DIR)/umfpack_heldout.csv,UMFPACK,$(DATA_DIR)/heldout.list)
	python3 eval_compare.py --title "HELDOUT (15 matrices)" --hyperlu $(DATA_DIR)/hyperlu_heldout.csv \
		--baselines $(DATA_DIR)/klu_heldout.csv,$(DATA_DIR)/umfpack_heldout.csv,$(BASE_DIR)/cktso_heldout.csv

eval-blind: bench
	@test -f $(DATA_DIR)/blind.list || python3 download_suitesparse.py --split blind --data-dir $(DATA_DIR)
	$(call RUN_LIST,./bench_hyperlu HyperLU,$(DATA_DIR)/hyperlu_blind.csv,HyperLU,$(DATA_DIR)/blind.list)
	$(call RUN_LIST,./bench_suitesparse KLU,$(DATA_DIR)/klu_blind.csv,KLU,$(DATA_DIR)/blind.list)
	$(call RUN_LIST,./bench_suitesparse UMFPACK,$(DATA_DIR)/umfpack_blind.csv,UMFPACK,$(DATA_DIR)/blind.list)
	python3 eval_compare.py --title "BLIND UNSEEN (15 matrices)" --hyperlu $(DATA_DIR)/hyperlu_blind.csv \
		--baselines $(DATA_DIR)/klu_blind.csv,$(DATA_DIR)/umfpack_blind.csv,$(BASE_DIR)/cktso_blind.csv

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
	rm -f bench_hyperlu bench_suitesparse bench_cktso bench_scaling
