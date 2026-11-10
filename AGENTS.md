# Coding agent entry point

Read [AGENT.md](AGENT.md) before integrating this module into another system.
It describes the external projected-endpoint API, synchronous concurrency,
mode switching, compositor contract, and integration acceptance checks.

Use [docs/PROJECTED_ENDPOINTS_INTEGRATION.md](docs/PROJECTED_ENDPOINTS_INTEGRATION.md)
and [scripts/integration/projected_endpoints_demo.py](scripts/integration/projected_endpoints_demo.py)
as the detailed contract and runnable example. Keep runtime algorithms and
frozen historical baselines unchanged unless the task explicitly requires it.
