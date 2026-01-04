"""VBG -> 2.5D 高程图转换与异步管理。"""

from __future__ import annotations

import math
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import yaml
from PIL import Image

from src.config import ElevationMapConfig
from src.mapping.tsdf_vbg import HashTSDFVoxelBlockGrid


@dataclass
class ElevationLayers:
    elevation: np.ndarray
    obstacle_min: np.ndarray
    obstacle_max: np.ndarray
    resolution: float
    origin_xy: Tuple[float, float]
    frame_id: str

    @property
    def shape(self) -> Tuple[int, int]:
        return self.elevation.shape


class ElevationMapGenerator:
    """将 TSDF VBG 投影为 2.5D 高程与障碍层。"""

    def __init__(self, cfg: ElevationMapConfig) -> None:
        self.cfg = cfg

    def generate(
        self,
        vbg: HashTSDFVoxelBlockGrid,
        bounds_xy: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    ) -> ElevationLayers:
        if bounds_xy:
            (min_x, min_y), (max_x, max_y) = bounds_xy
        else:
            min_x, min_y, _ = vbg.min_bound
            max_x, max_y, _ = vbg.max_bound

        resolution = self.cfg.resolution
        width = max(1, int(math.ceil((max_x - min_x) / resolution)) + 1)
        height = max(1, int(math.ceil((max_y - min_y) / resolution)) + 1)

        elevation = np.full((height, width), np.nan, dtype=np.float32)
        obstacle_min = np.full((height, width), np.nan, dtype=np.float32)
        obstacle_max = np.full((height, width), np.nan, dtype=np.float32)

        columns: Dict[Tuple[int, int], list] = {}
        for center, tsdf_val, weight in vbg.iter_filled_voxels(self.cfg.min_voxel_weight):
            x, y, z = center
            ix = int((x - min_x) / resolution)
            iy = int((y - min_y) / resolution)
            if ix < 0 or iy < 0 or ix >= width or iy >= height:
                continue
            columns.setdefault((iy, ix), []).append((z, weight))

        for (iy, ix), entries in columns.items():
            if len(entries) < self.cfg.min_points_per_cell:
                continue
            pair_array = np.asarray(entries, dtype=np.float32)
            zs = pair_array[:, 0]
            weights = pair_array[:, 1]
            order = np.argsort(zs)
            zs_sorted = zs[order]
            weights_sorted = weights[order]
            ground_band = zs_sorted[
                zs_sorted <= zs_sorted[0] + self.cfg.ground_clearance
            ]
            ground = float(np.mean(ground_band)) if ground_band.size > 0 else float(zs_sorted[0])
            elevation[iy, ix] = ground
            above_mask = zs_sorted > ground + self.cfg.obstacle_clearance
            if self.cfg.max_obstacle_height is not None:
                max_limit = ground + self.cfg.max_obstacle_height
                above_mask &= zs_sorted <= max_limit
            if not np.any(above_mask):
                continue

            min_mask = above_mask & (weights_sorted >= self.cfg.obstacle_min_weight)
            if np.any(min_mask):
                obstacle_min[iy, ix] = zs_sorted[min_mask].min()

            max_mask = above_mask & (weights_sorted >= self.cfg.obstacle_max_weight)
            if np.any(max_mask):
                obstacle_max[iy, ix] = zs_sorted[max_mask].max()

        return ElevationLayers(
            elevation=elevation,
            obstacle_min=obstacle_min,
            obstacle_max=obstacle_max,
            resolution=resolution,
            origin_xy=(min_x, min_y),
            frame_id=self.cfg.frame_id,
        )

    # ---- 保存 PNG + YAML ----
    def save_layers(self, layers: ElevationLayers, output_dir: str, prefix: str = "map") -> Path:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        assets = {
            "elevation": layers.elevation,
            "obstacle_min": layers.obstacle_min,
            "obstacle_max": layers.obstacle_max,
        }

        yaml_meta = {
            "frame_id": layers.frame_id,
            "resolution": layers.resolution,
            "origin": [layers.origin_xy[0], layers.origin_xy[1], 0.0],
            "layers": {},
        }

        for name, array in assets.items():
            png_name = f"{prefix}_{name}.png"
            stats = self._array_to_png(array, out_dir / png_name)
            yaml_meta["layers"][name] = {"image": png_name, **stats}

        yaml_path = out_dir / f"{prefix}.yaml"
        with yaml_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(yaml_meta, f, sort_keys=False, allow_unicode=True)
        return yaml_path

    def _array_to_png(self, array: np.ndarray, target: Path) -> Dict[str, float]:
        valid_mask = np.isfinite(array)
        if not np.any(valid_mask):
            encoded = np.full(array.shape, 65535, dtype=np.uint16)
            Image.fromarray(encoded, mode="I;16").save(target)
            return {"min": 0.0, "max": 0.0, "scale": 0.0, "nan": 65535}

        valid_values = array[valid_mask]
        min_val = float(np.nanmin(valid_values))
        max_val = float(np.nanmax(valid_values))
        if math.isclose(min_val, max_val):
            max_val = min_val + 1e-3
        scale = 65534.0 / (max_val - min_val)
        encoded = np.full(array.shape, 65535, dtype=np.uint16)
        encoded[valid_mask] = np.clip(
            ((array[valid_mask] - min_val) * scale).astype(np.int32),
            0,
            65534,
        ).astype(np.uint16)
        Image.fromarray(encoded, mode="I;16").save(target)
        return {"min": min_val, "max": max_val, "scale": scale, "nan": 65535}


class MapConversionManager:
    """在后台线程中触发 VBG -> 高程图转换。"""

    def __init__(self, generator: ElevationMapGenerator, workers: int = 2) -> None:
        self.generator = generator
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def trigger_async(
        self,
        vbg_snapshot: HashTSDFVoxelBlockGrid,
        output_dir: str,
        prefix: str,
        bounds_xy: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    ) -> Future:
        def _task():
            layers = self.generator.generate(vbg_snapshot, bounds_xy)
            return self.generator.save_layers(layers, output_dir, prefix)

        return self.pool.submit(_task)

    def shutdown(self, wait: bool = False) -> None:
        self.pool.shutdown(wait=wait)

