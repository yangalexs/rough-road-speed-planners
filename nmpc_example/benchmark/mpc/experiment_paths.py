"""Separate artifacts after the PL-road quadrature correction from diagnostics."""
from pathlib import Path
SOURCE_DIR=Path(__file__).resolve().parent
RUN_ROOT=SOURCE_DIR/'corrected_plant'
RUN_ROOT.mkdir(exist_ok=True)
BOUNDED=RUN_ROOT/'bounded_tune'
FULL=RUN_ROOT/'full_routes'
PREDICTOR=RUN_ROOT/'predictor_validation'
SEGMENTS=RUN_ROOT/'tuning_segments'
