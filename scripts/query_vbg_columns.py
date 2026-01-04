"""根据坐标批量查询 VBG 中的垂直柱体高度样本。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from src.mapping.column_query import VBGColumnQueryer
from src.mapping.tsdf_vbg import HashTSDFVoxelBlockGrid


def load_metadata(yaml_path: Path) -> Tuple[float, Tuple[float, float]]:
    """从高程图元数据提取分辨率和原点。"""
    with yaml_path.open("r", encoding="utf-8") as f:
        info = yaml.safe_load(f)
    resolution = float(info["resolution"])
    origin = tuple(float(v) for v in info["origin"][:2])
    return resolution, origin


def parse_coordinate(
    text: str, *, grid_mode: bool
) -> Tuple[float, float]:
    """将文本解析为世界坐标或网格行列（数值仍为浮点）。"""
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2:
        raise ValueError(f"坐标 '{text}' 必须为两列逗号分隔。")
    return float(parts[0]), float(parts[1])


def read_coordinates(
    source: Path, *, grid_mode: bool
) -> Iterable[Tuple[float, float]]:
    """从文件读取每一行的坐标（忽略空行/注释）。"""
    for raw in source.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        yield parse_coordinate(line, grid_mode=grid_mode)  # type: ignore[arg-type]


def grid_to_world(
    row: float, col: float, origin: Tuple[float, float], resolution: float
) -> Tuple[float, float]:
    """把网格索引转换为世界坐标。"""
    return origin[0] + col * resolution, origin[1] + row * resolution


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="批量查询 VBG 柱体，输出每个 (x,y/row,col) 的 TSDF 样本。"
    )
    parser.add_argument(
        "--yaml",
        type=Path,
        default=Path("artifacts/maps/icp_demo_final.yaml"),
        help="高程图 metadata 路径（决定 origin/resolution）。",
    )
    parser.add_argument(
        "--vbg",
        type=Path,
        default=Path("artifacts/vbg/latest_vbg.npz"),
        help="已保存的 hash TSDF voxel block grid。",
    )
    parser.add_argument(
        "--coords-file",
        type=Path,
        help="每行 'x,y' 或 'row,col' 的坐标文件；可注释(#)和空行。",
    )
    parser.add_argument(
        "--coord",
        action="append",
        help="单个坐标（同样格式），可多次指定。",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="将传入的坐标视为高程图的 (row, col) 网格索引而非世界坐标。",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.coord and not args.coords_file:
        parser.error("至少需要通过 --coord 或 --coords-file 传入一个坐标。")

    resolution, origin = load_metadata(args.yaml)
    vbg = HashTSDFVoxelBlockGrid.load(str(args.vbg))
    queryer = VBGColumnQueryer(
        vbg=vbg,
        resolution=resolution,
        origin_xy=origin,
    )

    coordinate_list: List[Tuple[float, float]] = []
    if args.coords_file:
        for coord in read_coordinates(args.coords_file, grid_mode=args.grid):
            coordinate_list.append(coord)
    if args.coord:
        for coord in args.coord:
            coordinate_list.append(parse_coordinate(coord, grid_mode=args.grid))

    for idx, (first, second) in enumerate(coordinate_list, start=1):
        if args.grid:
            x, y = grid_to_world(first, second, origin, resolution)
            label = f"网格 ({int(first)},{int(second)}) -> 世界 ({x:.3f},{y:.3f})"
        else:
            x, y = first, second
            label = f"世界 ({x:.3f},{y:.3f})"
        samples = queryer.query_world(x, y)
        print(f"{idx}. {label}，共 {len(samples)} 个柱体样本：")
        if not samples:
            print("   （无数据）")
            continue
        for sample in samples:
            print(
                f"   z={sample.center[2]:.3f} m | tsdf={sample.tsdf:.3f} | weight={sample.weight:.1f}"
            )


if __name__ == "__main__":
    main()

