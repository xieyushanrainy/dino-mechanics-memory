"""Isolated generalisation / stress-test experiment package (inference-only).

Nothing under experiments/generalisation_stress_test_v1/ modifies any existing
production file. Scripts here only import and reuse loader/inference logic
from the frozen exporter (scripts/export_material_routed_deformation_trajectory.py)
and the frozen library modules under src/dino_mechanics_memory/.
"""
