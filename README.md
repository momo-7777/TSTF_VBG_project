# 基于 TSDF 的稠密建图流水线

本项目使用 3D LiDAR 点云、预处理、SLAM 位姿与 TSDF Voxel Block Grid (VBG) 构建稠密三维模型，并通过投影生成 2.5D 高程图及辅助查询接口。

## 准备

1. 准备 Python 3.10+ 环境（兼容 `open3d>=0.18`）。
2. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
3. 将点云数据（支持 `.pcd` / `.ply` 等）放在某个目录，例如 `scans/`。
4. 如果使用 `pose_source=csv`，请准备包含 `timestamp,x,y,z,qx,qy,qz,qw` 的位姿 CSV；可选的 `timestamp.csv` 也可用于同步数据。

## 主要模块

- `src/preprocess/filtering.py`：点云预处理（距离滤波、采样、去噪、法线估计）。
- `src/slam/pose_source.py`：CSV/ROSBag/ICP 位姿提供器。
- `src/mapping/tsdf_vbg.py`：基于哈希的 TSDF VBG 结构，可导出 Open3D `VoxelBlockGrid`。
- `src/mapping/elevation_map.py`：VBG → 2.5D 高程图（含地面、障碍 min/max）并保存为 `.png/.yaml`，由后台线程异步触发。
- `src/mapping/column_query.py`：`VBGColumnQueryer` 根据 2.5D 网格坐标快速查询垂直柱体数据。
- `scripts/run_mapping.py`：端到端命令行，调度所有模块并保存最终 VBG 与高程图。

## 运行示例

```bash
python scripts/run_mapping.py run \
  --source-dir scans \
  --pose-csv logs/pose.csv \
  --prefix demo \
  --interval 100
```

python -m scripts.run_mapping --config configs/local_icp.yaml --prefix icp_demo

python scripts/visualize_elevation.py

python -m scripts.show_vbg_bounds
参数说明：

- `--source-dir`：点云文件目录。
- `--pose-csv` / `--rosbag`：与 `configs` 中 `pose_source` 对应的位姿源。
- `--prefix`：生成的高程图及其 `.yaml` 的前缀（默认 `map`）。
- `--interval`：覆盖配置中的 `conversion_interval`，控制每隔多少帧触发一次 VBG → 高程图转换。

运行后会在 `artifacts/maps/` 中以 `{prefix}_{frame}.png/.yaml` 形式生成高程图，并在 `artifacts/vbg/latest_vbg.npz` 保存 VBG 快照。脚本也会展示一次 `VBGColumnQueryer` 的查询示例。

## 使用配置文件

1. 编写或复制 YAML 配置（参见 `configs/` 目录），至少提供：
   ```yaml
   data:
     source_dir: scans
     pose_csv: logs/pose.csv
   ```
2. 通过 `--config configs/pipeline.yaml` 启动流水线。配置中 `mapping`、`elevation`、`query` 段可定制体素分辨率、转换周期、查权重等参数。

## 高程图与查询

- 生成的 `.yaml` 文件包含所有 `png` 图与 metadata（origin、resolution、min/max/scale）。
- 可利用 `artifacts/vbg/latest_vbg.npz` 加载 `HashTSDFVoxelBlockGrid`进一步分析。  
- 如果需要路径规划查询，可导入 `VBGColumnQueryer` 并传入 `columns = column_queryer.query_grid(row, col)` 或 `query_world(x, y)` 获取柱体 TSDF 样本。

python -m scripts.query_vbg_columns --coord 0.5,3.0

## 其他建议

- 预处理参数、SLAM 模式等均在 `src/config.py` 中的 dataclass 定义，可通过 YAML 或命令行覆盖。
- 若点云稀疏，可加大 `mapping.voxel_size` 与 `elevation.resolution`。
- 多次运行过程中，`artifacts/` 会累积数据，视需求清理或配置不同输出目录。

