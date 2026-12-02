# Contributing

* Use synthetic or public data only. Never commit confidential data, credentials or outputs derived from real portfolios.
* New analytical work: add a module function, an experiment in `experiments/registry.py`, a config in
  `configs/experiments/`, a page in `docs/modules/` (all eight sections) and tests.
* Include a simple baseline, and validate against simulated truth or an out-of-time backtest.
* Tag new assumptions in `docs/assumptions_register.md`.
* Before pushing: `ruff check src tests && ruff format --check src tests && mypy && pytest`.
