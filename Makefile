# All targets run locally. A release check never uploads an image.
RELEASE_IMAGE := $(IMAGE)
IMAGE ?= metainfer:all
PYTHON ?= python3
export IMAGE PYTHON

.PHONY: help image test docs-check docs-update replay verify smoke dsv41-scales release release-source lint format docs-site
.DEFAULT_GOAL := help

help:
	@printf '%s\n' \
	  'make lint         Run Ruff lint and check formatting' \
	  'make format       Format maintained Python files' \
	  'make docs-site    Build the searchable local documentation' \
	  'make release-source Verify and export HEAD to dist/' \
	  'make image        Build the full image (eight profiles + native)' \
	  'make docs-check   Check links, preview commands and naming conventions' \
	  'make docs-update  Refresh the environment variable reference' \
	  'make test         Run CPU tests without downloading dependencies' \
	  'make replay       Require all upstream source replay tests' \
	  'make verify       Check packaged runtimes and native isolation' \
	  'make smoke        Import worker engines and check routers (GPU)' \
	  'make dsv41-scales Check DeepSeek MXFP8 decode shards on one SM120 GPU' \
	  'make release      Build and validate a local release candidate'

image:
	bash tools/build_public.sh --all

test:
	bash tests/cpu.sh

docs-check:
	$(PYTHON) -B tools/check_naming.py
	$(PYTHON) -B -m unittest discover -s tests -p 'test_examples.py' -v

docs-update:
	$(PYTHON) -B tools/check_naming.py --write

replay:
	bash tests/cpu.sh --full

verify:
	bash tests/all.sh

smoke:
	bash tests/smoke.sh

dsv41-scales:
	bash tests/gpu/run.sh dsv41-scales

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -B tools/build_context.py --check

format:
	$(PYTHON) -m ruff format .

docs-site: docs-check
	$(PYTHON) -B tools/build_docs.py

release-source:
	$(PYTHON) -B tools/release.py --source-only

# Export once, test that archive, then build and check the immutable image ID.
release:
	$(PYTHON) -B tools/release.py $(if $(RELEASE_IMAGE),--image "$(RELEASE_IMAGE)")
