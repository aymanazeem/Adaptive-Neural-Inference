# Adaptive neural inference, common tasks.
# Uses the project venv; create it with `make install` if it does not exist.

# interpreter used to create the venv
PYTHON ?= python3
PY := ./.venv/bin/python
PIP := ./.venv/bin/pip

.PHONY: help install data test clean

help:
	@echo "Targets, in the order a fresh clone runs them:"
	@echo "  install   create ./.venv if missing and install the pinned packages (PYTHON=... picks Python 3.12 to 3.14)"
	@echo "  data      download CLINC150 and BERT at pinned versions, check their fingerprints, and summarise the data"
	@echo "  test      run the test suite"
	@echo "  clean     remove __pycache__"

install: $(PIP)
	$(PIP) install -r requirements.txt

# the project supports Python 3.12 to 3.14; the checks on GitHub use 3.13
$(PIP):
	@$(PYTHON) -c 'import sys; v = sys.version_info[:2]; sys.exit("Python 3.12 to 3.14 is needed, found %s. Try: make install PYTHON=python3.13" % sys.version.split()[0]) if not (3, 12) <= v <= (3, 14) else None'
	$(PYTHON) -m venv .venv

data:
	$(PY) -m src.download
	$(PY) -m src.data
	$(PY) -m src.tokens

test:
	$(PY) -m pytest -q

clean:
	find src tests -type d -name __pycache__ -prune -exec rm -rf {} +
