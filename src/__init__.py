"""Helpers for the MLMD iterative schema lab.

Modules are split by what they import so the unit tests can run without TFX:
config (stdlib), schema_curation (tensorflow-metadata), mlmd_lineage (ml-metadata),
report (stdlib), tfx_io (TFDV, TFMA; notebook only).
"""
