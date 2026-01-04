"""查看缓存文件内容。"""

import numpy as np
import sys
from pathlib import Path

npz_path = Path("artifacts/cache/scans.npz")
if not npz_path.exists():
    print(f"文件不存在: {npz_path}", file=sys.stderr)
    sys.exit(1)

npz = np.load(npz_path)
print(f"文件: {npz_path}")
print(f"大小: {npz_path.stat().st_size / 1024 / 1024:.2f} MB")
print(f"\n包含的键: {list(npz.keys())}\n")

for key in npz.files:
    arr = npz[key]
    if hasattr(arr, 'shape'):
        print(f"{key}:")
        print(f"  形状: {arr.shape}")
        print(f"  数据类型: {arr.dtype}")
        if arr.size > 0:
            if key == "points" and arr.ndim == 2 and arr.shape[1] == 3:
                # 专门处理点云坐标，显示 x, y, z 各自的范围
                print(f"  X 范围: [{arr[:, 0].min():.6f}, {arr[:, 0].max():.6f}]")
                print(f"  Y 范围: [{arr[:, 1].min():.6f}, {arr[:, 1].max():.6f}]")
                print(f"  Z 范围: [{arr[:, 2].min():.6f}, {arr[:, 2].max():.6f}]")
                print(f"  X 跨度: {arr[:, 0].max() - arr[:, 0].min():.6f}")
                print(f"  Y 跨度: {arr[:, 1].max() - arr[:, 1].min():.6f}")
                print(f"  Z 跨度: {arr[:, 2].max() - arr[:, 2].min():.6f}")
            else:
                print(f"  范围: [{arr.min():.6f}, {arr.max():.6f}]")
            if arr.ndim == 2 and arr.shape[0] > 0:
                print(f"  示例 (前3行):")
                for i in range(min(3, arr.shape[0])):
                    print(f"    {arr[i]}")
        print()
    else:
        print(f"{key}: {type(arr)} = {arr}")
        print()

