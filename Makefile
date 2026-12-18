PY ?= python3
SMOKE ?= /tmp/kd_smoke

.PHONY: help install lint format test smoke figures

help:
	@echo "make install  - install the package and dev tools (editable)"
	@echo "make lint     - check code style with ruff"
	@echo "make format   - auto-fix style with ruff"
	@echo "make test     - unit tests (resume, cache reuse, label budgets), ~4 min"
	@echo "make smoke    - run every script on tiny synthetic data (no downloads, CPU, ~2 min)"
	@echo "make figures  - report figures from results/*/report.json into figures/"

install:
	$(PY) -m pip install -e ".[dev,vit]"

lint:
	$(PY) -m ruff check .

test:
	$(PY) -m pytest -q $(PYTEST_ARGS) tests

figures:
	$(PY) scripts/make_figures.py --out figures

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

smoke:
	$(PY) scripts/feasibility.py --source dummy --device cpu --student tiny \
		--n-train 32 --n-val 16 --steps 6 \
		--out $(SMOKE)/feasibility --cache-dir $(SMOKE)/cache --no-cache
	$(PY) scripts/fewlabel_v2.py --data dummy --device cpu --student tiny \
		--pool 32 --n-val 16 --labeled 4 --steps 6 --eval-every 3 \
		--out $(SMOKE)/fewlabel_v2 --cache-dir $(SMOKE)/cache --no-cache
	$(PY) scripts/finetune_teacher.py --data dummy --device cpu --pool 32 --n-val 16 \
		--labeled 8 --steps 4 --eval-every 2 --input-size 98x126 \
		--out $(SMOKE)/finetune_teacher --cache-dir $(SMOKE)/cache --ckpt-dir $(SMOKE)/ck_ft
	$(PY) scripts/fewlabel_v2.py --data dummy --device cpu --student tiny \
		--pool 32 --n-val 16 --labeled 8 --steps 6 --eval-every 3 --recipes semi_edge \
		--teacher-file ft-small-lab8 --teacher-metric \
		--out $(SMOKE)/fewlabel_v2_ft --cache-dir $(SMOKE)/cache
	$(PY) scripts/fewlabel_v1.py --data dummy --device cpu --student tiny \
		--pool 32 --n-val 16 --labeled 4 --steps 6 --eval-every 3 \
		--out $(SMOKE)/fewlabel_v1 --cache-dir $(SMOKE)/cache --no-cache
