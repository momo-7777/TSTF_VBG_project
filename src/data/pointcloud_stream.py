"""点云帧迭代器，支持带时间戳的批量读取与缓存。"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d
from tqdm import tqdm

from src.config import DataConfig


@dataclass(slots=True)
class PointCloudFrame:
    """标准化的点云帧数据结构。"""

    timestamp: float
    frame_id: str
    points: np.ndarray  # (N, 3)
    normals: Optional[np.ndarray] = None  # (N, 3)
    intensity: Optional[np.ndarray] = None  # (N,)
    pose: Optional[np.ndarray] = None  # 4x4 SE3

    def to_o3d(self) -> o3d.geometry.PointCloud:
        """转换为 Open3D 点云。"""
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(self.points)
        if self.normals is not None:
            cloud.normals = o3d.utility.Vector3dVector(self.normals)
        if self.intensity is not None:
            colors = np.repeat(
                self.intensity[:, None] / np.max(self.intensity) if np.max(self.intensity) > 0 else 0.5,
                3,
                axis=1,
            )
            cloud.colors = o3d.utility.Vector3dVector(colors)
        return cloud

    def with_pose(self, pose: np.ndarray) -> "PointCloudFrame":
        return replace(self, pose=pose)


class PointCloudStream:
    """遍历磁盘目录中的点云文件，返回有序帧。"""

    _timestamp_pattern = re.compile(r"(\d{7,})")

    def __init__(self, cfg: DataConfig) -> None:
        self.cfg = cfg
        self.root = Path(cfg.source_dir)
        if not self.root.exists():
            raise FileNotFoundError(f"点云目录 {self.root} 不存在。")

        self.files = self._collect_files()
        if not self.files:
            raise FileNotFoundError(f"在 {self.root} 下未找到匹配的点云文件。")

        self.ts_table = self._load_timestamp_table(cfg.timestamp_csv)

    def _collect_files(self) -> List[Path]:
        exts = tuple(ext.lower() for ext in self.cfg.extensions)
        glob_pattern = "**/*" if self.cfg.recursive else "*"
        files = sorted(
            [
                p
                for p in self.root.glob(glob_pattern)
                if p.suffix.lower() in exts and p.is_file()
            ]
        )
        return files

    def _load_timestamp_table(self, csv_path: Optional[str]) -> Dict[str, float]:
        if not csv_path:
            return {}
        table: Dict[str, float] = {}
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"timestamp csv {path} 不存在。")
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if "frame_id" not in reader.fieldnames or "timestamp" not in reader.fieldnames:
                raise ValueError("timestamp_csv 需包含 frame_id 与 timestamp 列。")
            for row in reader:
                table[row["frame_id"]] = float(row["timestamp"])
        return table

    def __len__(self) -> int:
        return len(self.files)

    def __iter__(self) -> Iterator[PointCloudFrame]:
        iterable = tqdm(self.files, desc="Loading point clouds", leave=False)
        for idx, path in enumerate(iterable):
            yield self._load_frame(path, idx)

    def _load_frame(self, path: Path, idx: int) -> PointCloudFrame:
        cache_path = (
            Path(self.cfg.cache_dir) / f"{path.stem}.npz"
            if self.cfg.use_cache
            else None
        )
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)

        if cache_path and cache_path.exists() and cache_path.stat().st_mtime >= path.stat().st_mtime:
            data = np.load(cache_path)
            points = data["points"]
            normals = data["normals"] if "normals" in data else None
            intensity = data["intensity"] if "intensity" in data else None
        else:
            cloud = o3d.io.read_point_cloud(str(path))
            points = np.asarray(cloud.points, dtype=np.float32)
            normals = np.asarray(cloud.normals, dtype=np.float32) if cloud.has_normals() else None
            intensity = None
            if cache_path:
                np.savez_compressed(
                    cache_path,
                    points=points,
                    **({"normals": normals} if normals is not None else {}),
                    **({"intensity": intensity} if intensity is not None else {}),
                )

        timestamp = self._resolve_timestamp(path, idx)
        return PointCloudFrame(
            timestamp=timestamp,
            frame_id=path.stem,
            points=points,
            normals=normals,
            intensity=intensity,
        )

    def _resolve_timestamp(self, path: Path, idx: int) -> float:
        # 优先使用 CSV
        if path.stem in self.ts_table:
            return self.ts_table[path.stem]

        match = self._timestamp_pattern.search(path.stem)
        if match:
            token = match.group(1)
            if len(token) > 10:
                # 假定纳秒或皮秒
                return float(token) * 1e-9
            return float(token)
        # fallback: 使用索引
        return float(idx)

