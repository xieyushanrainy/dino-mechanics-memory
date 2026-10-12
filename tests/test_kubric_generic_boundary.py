import numpy as np

from experiments.kubric_generic_boundary_v1.audit_dataset import surface_gap


def test_surface_gap_is_symmetric_and_uses_nearest_points():
    left = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    right = np.array([[1.0, 0.0, 0.0], [8.0, 0.0, 0.0], [9.0, 0.0, 0.0]])

    assert surface_gap(left, right) == 1.0
    assert surface_gap(right, left) == 1.0
