"""点云预处理模块：滤波、去噪、降采样与法线估计。"""

from __future__ import annotations

from typing import Optional

import numpy as np
import open3d as o3d

from src.config import PreprocessConfig
from src.data.pointcloud_stream import PointCloudFrame


class PointCloudPreprocessor:
    """可配置的点云预处理流水线。"""

    def __init__(self, cfg: PreprocessConfig) -> None:
        self.cfg = cfg

    def process(self, frame: PointCloudFrame) -> PointCloudFrame:
        cloud = frame.to_o3d()
        cloud = self._range_filter(cloud)

        if len(cloud.points) == 0:
            return frame

        if self.cfg.voxel_down_sample:
            cloud = cloud.voxel_down_sample(self.cfg.voxel_down_sample)

        if self.cfg.stat_nb_neighbors > 0:
            cloud, _ = cloud.remove_statistical_outlier(
                nb_neighbors=self.cfg.stat_nb_neighbors,
                std_ratio=self.cfg.stat_std_ratio,
            )

        if self.cfg.radius > 0 and self.cfg.radius_nb_points > 0:
            cloud, _ = cloud.remove_radius_outlier(
                nb_points=self.cfg.radius_nb_points, radius=self.cfg.radius
            )

        if (
            self.cfg.uniform_down_sample_every_k
            and self.cfg.uniform_down_sample_every_k > 1
        ):
            cloud = cloud.uniform_down_sample(self.cfg.uniform_down_sample_every_k)

        if self.cfg.remove_ground:
            cloud = self._remove_ground(cloud)

        if self.cfg.estimate_normals or frame.normals is None:
            cloud.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=self.cfg.normal_radius, max_nn=self.cfg.normal_max_nn
                )
            )
            cloud.normalize_normals()

        points = np.asarray(cloud.points, dtype=np.float32)
        normals = np.asarray(cloud.normals, dtype=np.float32) if cloud.has_normals() else None

        return PointCloudFrame(
            timestamp=frame.timestamp,
            frame_id=frame.frame_id,
            points=points,
            normals=normals,
            intensity=frame.intensity,
            pose=frame.pose,
        )

    def _range_filter(self, cloud: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
        if self.cfg.min_range <= 0 and self.cfg.max_range <= 0:
            return cloud
        pts = np.asarray(cloud.points)
        dists = np.linalg.norm(pts, axis=1)
        mask = np.ones_like(dists, dtype=bool)
        if self.cfg.min_range > 0:
            mask &= dists >= self.cfg.min_range
        if self.cfg.max_range > 0:
            mask &= dists <= self.cfg.max_range
        idx = np.where(mask)[0]
        return cloud.select_by_index(idx)

    def _remove_ground(self, cloud: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
        if len(cloud.points) < 3:
            return cloud
        plane_model, inliers = cloud.segment_plane(
            distance_threshold=self.cfg.ground_distance,
            ransac_n=3,
            num_iterations=200,
        )
        ground_normal = np.array(plane_model[:3])
        dot = np.dot(
            ground_normal / np.linalg.norm(ground_normal),
            np.asarray(self.cfg.ground_normal) / np.linalg.norm(self.cfg.ground_normal),
        )
        if dot < 0.5:
            # 平面法线偏差过大，认为无效，直接返回
            return cloud
        return cloud.select_by_index(inliers, invert=True)

