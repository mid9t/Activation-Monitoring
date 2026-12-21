PYTHONPATH := src
export PYTHONPATH
PY ?= .venv/bin/python

.PHONY: test data cache llm probe thresholds counts handcheck score decide signals

test:
	$(PY) -m pytest

data:
	$(PY) scripts/01_build_data.py

cache:
	PYTHONPATH=src $(PY) scripts/02_cache_activations.py preflight

llm:
	$(PY) scripts/03_score_llamaguard.py

probe:
	VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $(PY) scripts/04_train_probe.py run

thresholds:
	$(PY) scripts/05_fit_thresholds.py

counts:
	$(PY) scripts/06_gate1_counts.py run

handcheck:
	$(PY) scripts/07_handcheck_sample.py draw

score:
	$(PY) scripts/08_handcheck_score.py blind

decide:
	$(PY) scripts/09_gate1_decide.py decide

signals:
	$(PY) scripts/10_fit_signals.py
