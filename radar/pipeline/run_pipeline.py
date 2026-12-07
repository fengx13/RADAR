#!/usr/bin/env python3
"""Compatibility alias for pipeline.run_pipeline_vnext.

The legacy single-T1 and two-time cohort modes, and pipeline/run_full_pipeline.py, were removed
on 2026-10-21 (simplification). The only pipeline is the longitudinal vNext replay.
"""
from radar.pipeline.run_pipeline_vnext import (  # noqa: F401
    create_parser, load_cases, main, pipeline_config, run_longitudinal_case, with_consistency,
)

if __name__ == "__main__":
    raise SystemExit(main())
