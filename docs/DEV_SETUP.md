# Development setup

Python 3.12, with uv `0.10.7` (the version `pyproject.toml` pins).

```bash
uv sync --extra dev
uv run python -m blueprint_pipeline.impacted_test_selection   # tests the change touches
uv run pytest tests -q                                        # the whole suite
uv run ruff check --select E4,E7,E9,F <changed files>        # the repo's lint standard
```

`ruff`'s default rule set reports thousands of old findings; the repo's lint
gate is `E4,E7,E9,F`. `make test` runs the suite.

Two tests need things this checkout does not have on its own: the
WebApp-mirror tests read the sibling `Blueprint-WebApp` checkout, and
`test_operator_door_checked_pull` assumes a non-root user.
