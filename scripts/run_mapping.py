"""运行端到端的 LiDAR->VBG->2.5D 高程图流水线。"""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import typer

from src.config import DataConfig, PipelineConfig, load_config
from src.data.pointcloud_stream import PointCloudStream
from src.mapping.column_query import VBGColumnQueryer
from src.mapping.elevation_map import ElevationMapGenerator, MapConversionManager
from src.mapping.tsdf_vbg import HashTSDFVoxelBlockGrid
from src.preprocess.filtering import PointCloudPreprocessor
from src.slam.pose_source import create_pose_provider


app = typer.Typer(help="基于 TSDF 的稠密建图与 2.5D 高程图生成。")


def _prepare_pipeline_config(
    config_path: Optional[str],
    source_dir: Optional[str],
) -> PipelineConfig:
    if config_path is not None:
        cfg = load_config(config_path)
        if source_dir:
            cfg.data.source_dir = source_dir
        return cfg
    if not source_dir:
        raise typer.BadParameter("缺少 config_path 与 source_dir，无法定位点云。")
    return PipelineConfig(data=DataConfig(source_dir=source_dir))


def _bounds_xy(snapshot: HashTSDFVoxelBlockGrid) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    min_x, min_y = snapshot.min_bound[:2]
    max_x, max_y = snapshot.max_bound[:2]
    if not np.isfinite(min_x) or not np.isfinite(min_y) or not np.isfinite(max_x) or not np.isfinite(max_y):
        return None
    return ((float(min_x), float(min_y)), (float(max_x), float(max_y)))


@app.command()
def run(
    source_dir: Optional[str] = typer.Option(
        None, "--source-dir", "-s", help="点云文件所在目录（可选，若使用 config 则可省略）。"
    ),
    config_path: Optional[str] = typer.Option(
        None, "--config", "-c", help="流水线配置文件（YAML）。"
    ),
    pose_csv: Optional[str] = typer.Option(
        None, "--pose-csv", help="位姿 CSV（当 pose_source=csv 时必填）。"
    ),
    rosbag_path: Optional[str] = typer.Option(
        None, "--rosbag", help="rosbag 文件（当 pose_source=rosbag 时必填）。"
    ),
    output_prefix: str = typer.Option("map", "--prefix", help="输出高程图文件名前缀。"),
    conversion_interval: Optional[int] = typer.Option(
        None, "--interval", help="覆盖配置中的高程图转换间隔（帧数）。"
    ),
) -> None:
    cfg = _prepare_pipeline_config(config_path, source_dir)
    stream = PointCloudStream(cfg.data)
    preprocessor = PointCloudPreprocessor(cfg.preprocess)
    provider = create_pose_provider(cfg.slam, pose_csv, rosbag_path)
    vbg = HashTSDFVoxelBlockGrid(cfg.mapping)
    generator = ElevationMapGenerator(cfg.elevation)
    manager = MapConversionManager(generator, cfg.elevation.async_workers)
    interval = conversion_interval if conversion_interval is not None else cfg.elevation.conversion_interval

    futures: List[Future] = []
    for idx, frame in enumerate(stream):
        processed = preprocessor.process(frame)
        pose = provider.get_pose(processed.timestamp, processed)
        vbg.integrate(processed.points, processed.normals, pose, processed.timestamp)

        if interval > 0 and (idx + 1) % interval == 0:
            snapshot = vbg.snapshot()
            bounds = _bounds_xy(snapshot)
            future = manager.trigger_async(
                snapshot,
                cfg.elevation.output_dir,
                f"{output_prefix}_{idx + 1}",
                bounds,
            )
            futures.append(future)

    final_snapshot = vbg.snapshot()
    final_future = manager.trigger_async(
        final_snapshot,
        cfg.elevation.output_dir,
        f"{output_prefix}_final",
        _bounds_xy(final_snapshot),
    )
    futures.append(final_future)

    for future in futures:
        yaml_path = future.result()
        typer.secho(f"高程图生成完成：{yaml_path}", fg=typer.colors.GREEN)

    manager.shutdown(wait=True)
    vbg.save(cfg.mapping.save_path)
    typer.secho(f"TSDF VBG 保存至：{cfg.mapping.save_path}", fg=typer.colors.BLUE)

    if np.any(np.isfinite(final_snapshot.min_bound[:2])):
        origin = (
            float(final_snapshot.min_bound[0]),
            float(final_snapshot.min_bound[1]),
        )
    else:
        origin = (0.0, 0.0)
    column_queryer = VBGColumnQueryer(
        final_snapshot, cfg.elevation.resolution, origin_xy=origin, cfg=cfg.query
    )
    if np.any(np.isfinite(final_snapshot.max_bound[:2])):
        sample_x = float((final_snapshot.min_bound[0] + final_snapshot.max_bound[0]) / 2)
        sample_y = float((final_snapshot.min_bound[1] + final_snapshot.max_bound[1]) / 2)
        column = column_queryer.query_world(sample_x, sample_y)
        if column:
            typer.secho(
                f"在 ({sample_x:.2f}, {sample_y:.2f}) 找到 {len(column)} 个体素样本，TSDF 中值 {column[len(column)//2].tsdf:.3f}",
                fg=typer.colors.CYAN,
            )
        else:
            typer.secho("样本点处未查询到体素柱。", fg=typer.colors.YELLOW)


if __name__ == "__main__":
    app()

