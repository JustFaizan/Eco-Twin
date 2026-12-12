PY ?= python3

.PHONY: install test reproduce quick clean

install:
	$(PY) -m pip install -r requirements.txt

test:            ## closed-form checks + generator/forest behaviour (about 1 s)
	$(PY) -m pytest -q tests

reproduce:       ## every experiment, about 4 minutes on 2 CPU cores
	$(PY) experiments/benchmark.py
	$(PY) experiments/detail_stats.py
	$(PY) experiments/typing_domain_check.py
	$(PY) experiments/fixed_point_check.py
	$(PY) experiments/bearing_sensitivity.py

quick:           ## smoke run: tests only
	$(MAKE) test

clean:
	rm -rf .pytest_cache __pycache__ */__pycache__
