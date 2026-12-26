# make setup && make weights && make test && make serve
PY := .venv/bin/python
MODELS ?= Beers-base Beers-CPT Beers-SFT
# A local lucid checkout to install in place of the release, e.g. LUCID=../lucid
LUCID ?=

.PHONY: setup weights test serve bench

setup:
	uv venv --allow-existing --python 3.14 .venv
	uv pip install --python $(PY) -e ".[dev]" $(if $(LUCID),-e $(LUCID))

weights:
	for m in $(MODELS); do .venv/bin/hf download ernie-research/$$m --local-dir weights/$$m || exit 1; done

# One precision at a time: the float32 model alone needs about 23 GB.
test:
	BEERS_DTYPE=bf16 $(PY) -m pytest
	BEERS_DTYPE=fp32 $(PY) -m pytest

serve:
	@$(PY) -m beers_lucid.server

bench:
	$(PY) -m benchmarks.steps
