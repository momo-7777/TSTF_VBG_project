"""配置数据结构与加载工具。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import yaml


@dataclass
class DataConfig:
    """点云与轨迹数据配置。"""

    source_dir: str
    pose_csv: Optional[str] = None
    timestamp_csv: Optional[str] = None
    extensions: Tuple[str, ...] = (".pcd", ".ply")
    recursive: bool = False
    cache_dir: str = "artifacts/cache"
    use_cache: bool = True


@dataclass
class PreprocessConfig:
    """点云预处理参数。"""

    min_range: float = 0.2
    max_range: float = 120.0
    voxel_down_sample: float = 0.05
    stat_nb_neighbors: int = 20
    stat_std_ratio: float = 2.0
    radius: float = 0.2
    radius_nb_points: int = 8
    uniform_down_sample_every_k: Optional[int] = None
    normal_radius: float = 0.3
    normal_max_nn: int = 30
    estimate_normals: bool = True
    remove_ground: bool = False
    ground_distance: float = 0.15
    ground_normal: Tuple[float, float, float] = (0.0, 0.0, 1.0)


@dataclass
class SLAMConfig:
    """位姿估计配置。"""

    pose_source: str = "csv"  # csv | icp
    lio_sam_topic: str = "/lio_sam/mapping/odometry"
    pose_interp: str = "slerp"
    initial_pose: Tuple[float, float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )  # x,y,z + quaternion


@dataclass
class MappingConfig:
    """TSDF VBG 参数。"""

    voxel_size: float = 0.1
    block_resolution: int = 16
    sdf_trunc: float = 0.3
    max_weight: float = 100.0
    device: str = "cpu"
    save_path: str = "artifacts/vbg/latest_vbg.npz"
    max_blocks: int = 400000
    weight_threshold: float = 1.0
    tsdf_threshold: float = 0.2


@dataclass
class ElevationMapConfig:
    """2.5D 高程图参数。"""

    resolution: float = 0.1
    min_points_per_cell: int = 3
    min_voxel_weight: float = 1.0
    ground_clearance: float = 0.15
    obstacle_clearance: float = 0.3
    obstacle_min_weight: float = 1.0
    obstacle_max_weight: float = 1.0
    max_obstacle_height: Optional[float] = 2.5
    nan_value: float = -1000.0
    png_scale: float = 100.0
    output_dir: str = "artifacts/maps"
    frame_id: str = "map"
    async_workers: int = 2
    conversion_interval: int = 50


@dataclass
class VisualizationConfig:
    """高程图可视化辅助配置。"""

    maps_dir: str = "artifacts/maps"
    final_basename: str = "map_final"
    heatmap_output: str = "artifacts/maps/heatmap_elevation.png"


@dataclass
class QueryConfig:
    """VBG 体素柱查询参数。"""

    min_weight: float = 1.0
    use_cache: bool = True


@dataclass
class PipelineConfig:
    """完整的建图流水线配置。"""

    data: DataConfig
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    slam: SLAMConfig = field(default_factory=SLAMConfig)
    mapping: MappingConfig = field(default_factory=MappingConfig)
    elevation: ElevationMapConfig = field(default_factory=ElevationMapConfig)
    query: QueryConfig = field(default_factory=QueryConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)


def _build_config(cls, raw: Optional[Dict]) -> object:
    if raw is None:
        return cls() if callable(cls) else None
    return cls(**raw)


def load_config(path: str) -> PipelineConfig:
    """从 YAML 加载配置。"""

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not raw or "data" not in raw:
        raise ValueError("配置文件必须至少包含 data 段。")

    return PipelineConfig(
        data=DataConfig(**raw["data"]),
        preprocess=PreprocessConfig(**raw.get("preprocess", {})),
        slam=SLAMConfig(**raw.get("slam", {})),
        mapping=MappingConfig(**raw.get("mapping", {})),
        elevation=ElevationMapConfig(**raw.get("elevation", {})),
        query=QueryConfig(**raw.get("query", {})),
    )


def dump_config(config: PipelineConfig, path: str) -> None:
    """保存配置到 YAML。"""

    def _asdict(obj):
        if hasattr(obj, "__dataclass_fields__"):
            return {k: _asdict(getattr(obj, k)) for k in obj.__dataclass_fields__}
        if isinstance(obj, (list, tuple)):
            return [_asdict(v) for v in obj]
        return obj

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        yaml.safe_dump(_asdict(config), f, sort_keys=False, allow_unicode=True)

