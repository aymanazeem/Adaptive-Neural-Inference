# Adaptive neural inference, common tasks.
# Uses the project venv; create it with `make install` if it does not exist.

# interpreter used to create the venv
PYTHON ?= python3
PY := ./.venv/bin/python
PIP := ./.venv/bin/pip
# print progress as it happens, even through a pipe such as `tee`
export PYTHONUNBUFFERED := 1

.PHONY: help install data train evaluate benchmark charts test smoke clean

help:
	@echo "Targets, in the order a fresh clone runs them:"
	@echo "  install   create ./.venv if missing and install the pinned packages (PYTHON=... picks Python 3.12 to 3.14)"
	@echo "  data      download CLINC150 and BERT at pinned versions, check their fingerprints, and summarise the data and the network"
	@echo "  train     fine-tune every model with every seed, then save what each exit says (hours, on Apple's GPU)"
	@echo "  evaluate  choose every setting on validation data, then judge every model on the test requests"
	@echo "  benchmark time every model answering requests on the CPU and Apple's GPU (about an hour and a half; on mains power, with other work stopped)"
	@echo "  charts    draw the README's charts from the evaluation's and benchmark's results"
	@echo "  test      run the test suite"
	@echo "  smoke     run the whole pipeline at toy scale on the CPU, in a throwaway folder, in under a minute"
	@echo "  clean     remove __pycache__"

# On Linux, PyTorch's CPU-only build goes in first: the default Linux build brings gigabytes of GPU
# libraries this project never uses. On an Apple Silicon Mac the standard build is the right one.
install: $(PIP)
ifeq ($(shell uname -s),Linux)
	$(PIP) install --no-deps --index-url https://download.pytorch.org/whl/cpu "$$(grep '^torch==' requirements.txt)"
endif
	$(PIP) install -r requirements.txt

# the project supports Python 3.12 to 3.14; the checks on GitHub use 3.13
$(PIP):
	@$(PYTHON) -c 'import sys; v = sys.version_info[:2]; sys.exit("Python 3.12 to 3.14 is needed, found %s. Try: make install PYTHON=python3.13" % sys.version.split()[0]) if not (3, 12) <= v <= (3, 14) else None'
	$(PYTHON) -m venv .venv

data:
	$(PY) -m src.download
	$(PY) -m src.data
	$(PY) -m src.tokens
	$(PY) -m src.flops

train:
	$(PY) -m src.train
	$(PY) -m src.predict

evaluate:
	$(PY) -m src.evaluate

# caffeinate, where macOS has it, keeps the machine awake while it times.
benchmark:
	$$(command -v caffeinate >/dev/null && echo caffeinate -i -s) $(PY) -m src.benchmark

charts:
	$(PY) -m src.charts

test:
	$(PY) -m pytest -q

smoke:
	$(PY) -m tests.smoke

clean:
	find src tests -type d -name __pycache__ -prune -exec rm -rf {} +
