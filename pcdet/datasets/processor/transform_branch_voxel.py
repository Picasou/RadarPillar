"""Minimal per-branch voxelization for the transform backbone."""
from functools import partial

import numpy as np
import torch


class TransformBranchVoxelizer:
    def __init__(self, model_cfg, point_cloud_range, training):
        self.model_cfg = model_cfg
        self.training = training
        self.branches = model_cfg.BRANCHES
        self._generators = {}
        self.point_cloud_range = np.asarray(point_cloud_range, dtype=np.float32)

    def __call__(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.__call__, config=config)
        points = data_dict['points']
        for branch in self.branches:
            name = branch.NAME
            voxels, coords, counts = self._voxelize(points, branch, name)
            data_dict[f'{name}_voxels'] = voxels
            data_dict[f'{name}_voxel_coords'] = coords
            data_dict[f'{name}_voxel_num_points'] = counts
        return data_dict

    def _voxelize(self, points, branch, name):
        points_np = points if isinstance(points, np.ndarray) else points.detach().cpu().numpy()
        voxel_size = list(branch.VOXEL_SIZE)
        point_range = list(branch.POINT_CLOUD_RANGE)
        mode = 'train' if self.training else 'test'
        generator = self._generators.get(name)
        if generator is None:
            from spconv.pytorch.utils import PointToVoxel
            generator = PointToVoxel(
                vsize_xyz=voxel_size, coors_range_xyz=point_range,
                num_point_features=points_np.shape[1],
                max_num_voxels=branch.MAX_NUMBER_OF_VOXELS[mode],
                max_num_points_per_voxel=branch.MAX_POINTS_PER_VOXEL)
            self._generators[name] = generator
        output = generator(torch.from_numpy(points_np).float())
        voxels, coords, counts = [value.cpu().numpy() for value in output]
        return voxels, coords, counts
