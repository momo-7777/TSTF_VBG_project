"""基于哈希的 TSDF 体素块网格实现。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

from src.config import MappingConfig


@dataclass
class VoxelBlock:
    coord: Tuple[int, int, int]
    tsdf: np.ndarray  # (R, R, R)
    weight: np.ndarray  # (R, R, R)
    updated_at: float


class HashTSDFVoxelBlockGrid:
    """使用哈希表管理的 TSDF Voxel Block Grid。"""

    def __init__(self, cfg: MappingConfig) -> None:
        self.cfg = cfg
        self.voxel_size = cfg.voxel_size
        self.block_resolution = cfg.block_resolution
        self.sdf_trunc = cfg.sdf_trunc
        self.max_weight = cfg.max_weight
        self.blocks: Dict[Tuple[int, int, int], VoxelBlock] = {}
        self.block_length = self.voxel_size * self.block_resolution
        self.min_bound = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
        self.max_bound = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
        self.num_points_integrated = 0

    # -------- Block helpers --------
    def _block_key_from_point(self, point: np.ndarray) -> Tuple[int, int, int]:
        return tuple(np.floor(point / self.block_length).astype(int))

    def _ensure_block(self, key: Tuple[int, int, int], timestamp: float) -> VoxelBlock:
        if key not in self.blocks:
            res = self.block_resolution
            self.blocks[key] = VoxelBlock(
                coord=key,
                tsdf=np.ones((res, res, res), dtype=np.float32),
                weight=np.zeros((res, res, res), dtype=np.float32),
                updated_at=timestamp,
            )
        block = self.blocks[key]
        block.updated_at = max(block.updated_at, timestamp)
        return block

    def _voxel_index(self, point: np.ndarray) -> np.ndarray:
        return np.floor(point / self.voxel_size).astype(int)

    # -------- Integration --------
    def integrate(self, points: np.ndarray, normals: Optional[np.ndarray], pose: np.ndarray, timestamp: float) -> None:
        """融合单帧点云。"""

        if points.size == 0:
            return
        if pose.shape != (4, 4):
            raise ValueError("pose 需要 4x4 SE3 矩阵。")

        homog = np.ones((points.shape[0], 4), dtype=np.float64)
        homog[:, :3] = points
        world = (pose @ homog.T).T[:, :3]
        if normals is not None:
            normals_world = (pose[:3, :3] @ normals.T).T
        else:
            sensor_origin = pose[:3, 3]
            directions = world - sensor_origin
            directions /= np.linalg.norm(directions, axis=1, keepdims=True) + 1e-6
            normals_world = directions

        self.min_bound = np.minimum(self.min_bound, world.min(axis=0))
        self.max_bound = np.maximum(self.max_bound, world.max(axis=0))

        for point, normal in zip(world, normals_world):
            self._integrate_point(point, normal, timestamp)
        self.num_points_integrated += len(world)

    def _integrate_point(self, point: np.ndarray, normal: np.ndarray, timestamp: float) -> None:
        trunc = self.sdf_trunc
        # 搜索一个包围盒
        min_corner = point - trunc
        max_corner = point + trunc
        min_idx = self._voxel_index(min_corner)
        max_idx = self._voxel_index(max_corner)

        for ix in range(min_idx[0], max_idx[0] + 1):
            for iy in range(min_idx[1], max_idx[1] + 1):
                for iz in range(min_idx[2], max_idx[2] + 1):
                    voxel_center = (
                        np.array([ix, iy, iz], dtype=np.float64) + 0.5
                    ) * self.voxel_size
                    signed_distance = np.dot(voxel_center - point, normal)
                    if signed_distance < -trunc or signed_distance > trunc:
                        continue
                    tsdf = np.clip(signed_distance / trunc, -1.0, 1.0)
                    voxel_idx = np.array([ix, iy, iz])
                    block_key = tuple(np.floor(voxel_idx / self.block_resolution).astype(int))
                    block = self._ensure_block(block_key, timestamp)
                    local_idx = tuple((voxel_idx - np.array(block_key) * self.block_resolution).astype(int))
                    prev_tsdf = block.tsdf[local_idx]
                    prev_weight = block.weight[local_idx]
                    new_weight = min(self.max_weight, prev_weight + 1.0)
                    block.tsdf[local_idx] = (prev_tsdf * prev_weight + tsdf) / new_weight
                    block.weight[local_idx] = new_weight

    # -------- Export / iter --------
    def iter_filled_voxels(self, min_weight: float = 1.0) -> Iterator[Tuple[np.ndarray, float, float]]:
        """遍历满足权重条件的体素，返回 (世界坐标, tsdf, weight)。"""

        for block_key, block in self.blocks.items():
            mask = block.weight >= min_weight
            if not np.any(mask):
                continue
            coords = np.argwhere(mask)
            block_origin = np.array(block_key) * self.block_resolution
            for coord in coords:
                global_idx = block_origin + coord
                center = (global_idx.astype(np.float64) + 0.5) * self.voxel_size
                tsdf_val = block.tsdf[tuple(coord)]
                weight_val = block.weight[tuple(coord)]
                yield center, tsdf_val, weight_val

    def extract_surface_points(
        self,
        weight_threshold: Optional[float] = None,
        tsdf_threshold: Optional[float] = None,
    ) -> np.ndarray:
        weight_threshold = (
            self.cfg.weight_threshold if weight_threshold is None else weight_threshold
        )
        tsdf_threshold = (
            self.cfg.tsdf_threshold if tsdf_threshold is None else tsdf_threshold
        )
        points = []
        for center, tsdf_value, weight in self.iter_filled_voxels(weight_threshold):
            if abs(tsdf_value) <= tsdf_threshold:
                points.append(center)
        if not points:
            return np.empty((0, 3), dtype=np.float32)
        return np.vstack(points).astype(np.float32)

    def save(self, path: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.blocks:
            block_keys = np.array(list(self.blocks.keys()), dtype=np.int32)
            tsdf_stack = np.stack([blk.tsdf for blk in self.blocks.values()], axis=0)
            weight_stack = np.stack([blk.weight for blk in self.blocks.values()], axis=0)
        else:
            res = self.block_resolution
            block_keys = np.empty((0, 3), dtype=np.int32)
            tsdf_stack = np.empty((0, res, res, res), dtype=np.float32)
            weight_stack = np.empty((0, res, res, res), dtype=np.float32)
        np.savez_compressed(
            target,
            block_keys=block_keys,
            tsdf=tsdf_stack,
            weight=weight_stack,
            voxel_size=self.voxel_size,
            block_resolution=self.block_resolution,
            sdf_trunc=self.sdf_trunc,
            max_weight=self.max_weight,
        )

    @classmethod
    def load(cls, path: str) -> "HashTSDFVoxelBlockGrid":
        data = np.load(path)
        cfg = MappingConfig(
            voxel_size=float(data["voxel_size"]),
            block_resolution=int(data["block_resolution"]),
            sdf_trunc=float(data["sdf_trunc"]),
            max_weight=float(data["max_weight"]),
            save_path=path,
        )
        grid = cls(cfg)
        block_keys = data["block_keys"]
        for idx, key in enumerate(block_keys):
            grid.blocks[tuple(int(v) for v in key)] = VoxelBlock(
                coord=tuple(int(v) for v in key),
                tsdf=data["tsdf"][idx],
                weight=data["weight"][idx],
                updated_at=0.0,
            )
        return grid

    def snapshot(self) -> "HashTSDFVoxelBlockGrid":
        clone = HashTSDFVoxelBlockGrid(self.cfg)
        for key, block in self.blocks.items():
            clone.blocks[key] = VoxelBlock(
                coord=block.coord,
                tsdf=block.tsdf.copy(),
                weight=block.weight.copy(),
                updated_at=block.updated_at,
            )
        clone.min_bound = self.min_bound.copy()
        clone.max_bound = self.max_bound.copy()
        clone.num_points_integrated = self.num_points_integrated
        return clone

    def to_open3d_vbg(self):
        """可选：导出到 Open3D VoxelBlockGrid。"""
        try:
            import open3d as o3d
        except ImportError as exc:
            raise ImportError("需要 open3d>=0.18 才能导出 VBG。") from exc

        vbg = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight"),
            attr_dtypes=(o3d.core.Dtype.Float32, o3d.core.Dtype.Float32),
            attr_channels=(1, 1),
            voxel_size=self.voxel_size,
            block_resolution=self.block_resolution,
            sdf_trunc=self.sdf_trunc,
        )
        if not self.blocks:
            return vbg

        block_keys = np.array(list(self.blocks.keys()), dtype=np.int32)
        hashmap = vbg.hashmap()
        hashmap.activate(o3d.core.Tensor(block_keys, dtype=o3d.core.Dtype.Int32))
        buf_indices = hashmap.active_buf_indices()
        tsdf_attr = vbg.attr("tsdf")
        weight_attr = vbg.attr("weight")
        tsdf_stack = np.stack([blk.tsdf for blk in self.blocks.values()], axis=0)[..., None]
        weight_stack = np.stack([blk.weight for blk in self.blocks.values()], axis=0)[..., None]
        tsdf_attr[buf_indices] = o3d.core.Tensor(tsdf_stack, dtype=o3d.core.Dtype.Float32)
        weight_attr[buf_indices] = o3d.core.Tensor(weight_stack, dtype=o3d.core.Dtype.Float32)
        return vbg

