PYTHON ?= .venv/bin/python
SYSTEM_PYTHON ?= python3

.PHONY: setup doctor check fast slow all lint type demo clean

setup:
	test -d .venv || $(SYSTEM_PYTHON) -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

doctor:
	@echo "== Python =="
	@if [ -x "$(PYTHON)" ]; then "$(PYTHON)" --version; else echo "missing $(PYTHON) (run 'make setup' or override PYTHON=...)"; fi
	@echo "== Compilers & sandbox tools =="
	@command -v cc >/dev/null 2>&1 && cc --version | head -n 1 || echo "missing: cc"
	@command -v g++ >/dev/null 2>&1 && g++ --version | head -n 1 || echo "missing: g++"
	@command -v prlimit >/dev/null 2>&1 && echo "ok: prlimit" || echo "missing: prlimit (util-linux)"
	@if command -v bwrap >/dev/null 2>&1 && bwrap --unshare-net --ro-bind / / /bin/true >/dev/null 2>&1; then \
		echo "ok: bwrap --unshare-net"; \
	else \
		echo "unavailable: bwrap --unshare-net"; \
	fi
	@if command -v unshare >/dev/null 2>&1 && unshare -n /bin/true >/dev/null 2>&1; then \
		echo "ok: unshare -n"; \
	else \
		echo "unavailable: unshare -n"; \
	fi
	@echo "== Python packages =="
	@if [ -x "$(PYTHON)" ]; then \
		"$(PYTHON)" -c "import importlib.metadata as m; [print(f'{p}: {m.version(p)}') for p in ['fastapi','uvicorn','httpx','pydantic','python-dotenv','pytest','ruff','mypy']]" 2>&1 || true; \
	fi

check: fast lint type

# The fast tier: every test that does not require the slow (real process /
# long sleep) marker. Today only the unshare parametrization skips itself.
fast:
	$(PYTHON) -m pytest -m "not slow" --durations=10

slow:
	$(PYTHON) -m pytest -m slow --durations=10

all:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests

type:
	$(PYTHON) -m mypy src

demo:
	$(PYTHON) -m src.three_agent_demo

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache
