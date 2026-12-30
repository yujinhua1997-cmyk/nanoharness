# Contributing to NanoHarness

Use Python 3.11 or newer. The runtime and offline test suite use only the standard library. No model credentials are required.

## Local checks

From the repository root on macOS or Linux, run the following commands.

```sh
export PYTHONPATH=src
python3 -W error::ResourceWarning -m unittest discover -s tests -v
python3 examples/quickstart_agent.py
python3 examples/durable_workflow.py
python3 benchmarks/retrieval.py
```

On PowerShell, set `$env:PYTHONPATH = "src"` and use `python` in place of `python3`. To check the package build, install the project into a clean virtual environment with `python -m pip install .` and rerun the tests without setting `PYTHONPATH`.

## Pull requests

- Explain the behavior change, compatibility impact and tests. Keep runtime dependencies at zero.
- Include a regression test for bug fixes. Use synthetic data, temporary stores and offline model responses. Never commit credentials, private conversations, database files or tool artifacts.
- For schema changes, test a database created by an earlier release and document upgrade and rollback limits.
- For retrieval changes, compare ranked IDs and scores with full scans. Include narrow and broad queries. The [benchmark notes](benchmarks/README.md) describe the workloads. Report the environment, sample count, throughput and tail latency. Timing thresholds are machine dependent.
- Update both [English](README.md) and [Chinese](README_CN.md) documentation for public behavior changes.

Follow the [security policy](SECURITY.md) for sensitive reports. Contributions are distributed under the repository's [MIT license](LICENSE).

For optional retrieval changes, install the DuckDB extra with `python -m pip install '.[duckdb]'` and run `python examples/duckdb_retrieval.py` plus `python benchmarks/vector_search.py`. Test the core package in a clean environment without the extra as well.
