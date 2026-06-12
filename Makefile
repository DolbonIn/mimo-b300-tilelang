PYTHON ?= python
EXP ?= M0_ACCEPT_SGLANG_BASELINE
LEDGER ?= runs/ledger.jsonl

.PHONY: test list-experiments dry-run summarize env nsys-baseline ncu-moe pack

test:
	$(PYTHON) -m pytest -q

list-experiments:
	$(PYTHON) scripts/list_experiments.py

dry-run:
	$(PYTHON) scripts/run_experiment.py --id $(EXP) --dry-run --ledger $(LEDGER)

summarize:
	$(PYTHON) scripts/summarize_results.py --ledger $(LEDGER) --out reports/summary.md

env:
	$(PYTHON) scripts/collect_env.py --out runs/env.json

nsys-baseline:
	bash scripts/nsys_profile.sh baseline

ncu-moe:
	bash scripts/ncu_profile.sh mxfp4_moe

pack:
	bash scripts/create_git_bundle.sh
