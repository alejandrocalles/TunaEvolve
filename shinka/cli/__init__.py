"""Commands that read a run's output folder: `tuna_status` and `tuna_export`.

They start fast on a login node: they never import the runner, the database,
the LLM clients or pandas, only modules that load quickly.
"""
