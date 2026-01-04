"""基于 2.5D 网格快速定位 VBG 垂直柱体。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from src.config import QueryConfig
from src.mapping.tsdf_vbg import HashTSDFVoxelBlockGrid


@dataclass(frozen=True)
class VoxelColumnSample:
    center: np.ndarray
    tsdf: float
    weight: float


class VBGColumnQueryer:
    """通过 2.5D 网格坐标快速索引 VBG 中的垂直柱体数据。"""

    def __init__(
        self,
        vbg: HashTSDFVoxelBlockGrid,
        resolution: float,
        origin_xy: Optional[Tuple[float, float]] = None,
        cfg: Optional[QueryConfig] = None,
    ) -> None:
        if resolution <= 0:
            raise ValueError("resolution 必须大于 0。")
        self.vbg = vbg
        self.resolution = resolution
        origin = origin_xy if origin_xy is not None else (0.0, 0.0)
        self.origin = np.array(origin, dtype=np.float64)
        self.min_weight = cfg.min_weight if cfg is not None else 1.0
        self.use_cache = cfg.use_cache if cfg is not None else True
        self._index: Dict[Tuple[int, int], List[VoxelColumnSample]] = {}
        self._built = False
        if self.use_cache:
            self.refresh()

    def refresh(self) -> None:
        """重新构建反向索引。"""
        self._index.clear()
        for center, tsdf, weight in self.vbg.iter_filled_voxels(self.min_weight):
            key = self._world_to_grid_key(center[0], center[1])
            if key is None:
                continue
            self._index.setdefault(key, []).append(
                VoxelColumnSample(center=center, tsdf=tsdf, weight=weight)
            )
        for samples in self._index.values():
            samples.sort(key=lambda sample: sample.center[2])
        self._built = True

    def _world_to_grid_key(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        rel = np.array([x, y], dtype=np.float64) - self.origin
        ix = int(np.floor(rel[0] / self.resolution))
        iy = int(np.floor(rel[1] / self.resolution))
        return iy, ix

    def _ensure_index(self) -> None:
        if not self._built:
            self.refresh()

    def query_world(self, x: float, y: float) -> List[VoxelColumnSample]:
        """根据世界坐标查询垂直柱体。"""
        self._ensure_index()
        key = self._world_to_grid_key(x, y)
        if key is None:
            return []
        return self._index.get(key, []).copy()

    def query_grid(self, row: int, col: int) -> List[VoxelColumnSample]:
        """根据网格行列查询垂直柱体（与高程图同向）。"""
        self._ensure_index()
        return self._index.get((row, col), []).copy()

    def iter_columns(self) -> Iterable[Tuple[Tuple[int, int], List[VoxelColumnSample]]]:
        """遍历每个网格单元及其柱体样本。"""
        self._ensure_index()
        return ((key, samples.copy()) for key, samples in self._index.items())

