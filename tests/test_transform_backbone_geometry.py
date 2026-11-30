import numpy as np


def branch_geometry():
    return {
        'near': ((0, -30, -10, 34, 30, 10), (0, -30, -10, 30, 30, 10), (1, .5, 20)),
        'middle': ((30, -20, -10, 184, 20, 10), (30, -20, -10, 180, 20, 10), (1, .8, 20)),
        'far': ((180, -10, -10, 300, 10, 10), (180, -10, -10, 300, 10, 10), (2, 1, 20)),
    }


def test_grid_sizes_and_ownership_boundaries():
    specs = branch_geometry()
    near_range, _, near_voxel = specs['near']
    assert tuple(round((near_range[i + 3] - near_range[i]) / near_voxel[i]) for i in range(3)) == (34, 120, 1)
    assert specs['near'][1][0] <= 29.99 < specs['near'][1][3]
    assert specs['middle'][1][0] <= 30. < specs['middle'][1][3]
    assert specs['middle'][1][0] <= 179.99 < specs['middle'][1][3]
    assert specs['far'][1][0] <= 180. < specs['far'][1][3]


def test_transition_band_masks():
    x = np.array([0., 29., 30., 179., 180., 299.])
    assert np.array_equal((x >= 0) & (x < 30), [1, 1, 0, 0, 0, 0])
    assert np.array_equal((x >= 30) & (x < 180), [0, 0, 1, 1, 0, 0])
