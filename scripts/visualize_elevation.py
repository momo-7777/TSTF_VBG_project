"""
读取高程图并生成热力图（支持高度截断，颜色映射严格一致）。
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import yaml
from imageio.v2 import imread
from matplotlib.colors import Normalize


class LayerMap(NamedTuple):
    data: np.ndarray


def load_layer_map(yaml_path: Path, png_path: Path, layer_name: str) -> LayerMap:
    """从 YAML 与 PNG 中恢复指定图层的高度数据。"""
    with yaml_path.open("r", encoding="utf-8") as f:
        info = yaml.safe_load(f)

    layer = info["layers"].get(layer_name)
    if layer is None:
        raise KeyError(f"图层 {layer_name} 不存在。")

    scale = layer["scale"]
    min_h = layer["min"]
    nan_mark = layer["nan"]

    raw = imread(str(png_path)).astype(np.float32)
    raw[raw == nan_mark] = np.nan

    elevation = raw / scale + min_h
    return LayerMap(elevation)


def plot_heatmap(
    elevation: np.ndarray,
    output_path: Path,
    title: str,
    cbar_label: str = "Height (m)",
    cmap: str = "inferno",
    norm: Optional[Normalize] = None,
    clip_max: Optional[float] = None,
) -> None:
    """将高度数据渲染为热力图并保存。"""
    display_data = elevation.copy()

    # 截断高度（NaN 保持不变）
    if clip_max is not None:
        valid = np.isfinite(display_data)
        display_data[valid] = np.clip(display_data[valid], None, clip_max)

    plt.figure(figsize=(7, 7))
    plt.axis("off")

    im = plt.imshow(
        display_data,
        cmap=cmap,
        origin="lower",
        norm=norm,
    )

    plt.colorbar(im, label=cbar_label)
    plt.title(title)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    base = Path("artifacts/maps")
    basename = "icp_demo_final"

    # ===== 高度截断阈值（米），None 表示不截断 =====
    max_height_clip: Optional[float] = 2.5

    layers = [
        ("elevation", "heatmap_elevation.png", "Elevation", "Height (m)", "inferno"),
        ("obstacle_min", "heatmap_obstacle_min.png", "Obstacle Min", "Height (m)", "inferno"),
        ("obstacle_max", "heatmap_obstacle_max.png", "Obstacle Max", "Height (m)", "inferno"),
    ]

    yaml_path = base / f"{basename}.yaml"

    # ===== 读取所有图层 =====
    layer_maps = []
    for layer_name, *_ in layers:
        png_path = base / f"{basename}_{layer_name}.png"
        layer_maps.append(load_layer_map(yaml_path, png_path, layer_name))

    # ===== 计算真实全局 min / max（基于数据本身）=====
    all_values = np.concatenate(
        [layer.data[np.isfinite(layer.data)] for layer in layer_maps]
    )

    global_min = float(np.min(all_values))
    global_max = float(np.max(all_values))

    if max_height_clip is not None:
        global_max = min(global_max, max_height_clip)

    norm = Normalize(vmin=global_min, vmax=global_max)

    print(f"[INFO] Colorbar range: {global_min:.3f} ~ {global_max:.3f} m")

    # ===== 绘制热力图 =====
    for (layer_name, heatmap_name, title, cbar_label, cmap), layer in zip(
        layers, layer_maps
    ):
        plot_heatmap(
            elevation=layer.data,
            output_path=base / heatmap_name,
            title=title,
            cbar_label=cbar_label,
            cmap=cmap,
            norm=norm,
            clip_max=max_height_clip,
        )


if __name__ == "__main__":
    main()
