"""位姿提供器：CSV/LIO-SAM/ICP。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from src.config import SLAMConfig
from src.data.pointcloud_stream import PointCloudFrame


def _pose_matrix(translation: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    rot = Rotation.from_quat(quaternion)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rot.as_matrix()
    pose[:3, 3] = translation
    return pose


def _pose_from_tuple(values: Tuple[float, float, float, float, float, float, float]) -> np.ndarray:
    xyz = np.asarray(values[:3], dtype=np.float64)
    quat = np.asarray(values[3:], dtype=np.float64)
    return _pose_matrix(xyz, quat)


class PoseProvider(ABC):
    """统一的位姿接口。"""

    @abstractmethod
    def get_pose(self, timestamp: float, frame: PointCloudFrame) -> np.ndarray:
        ...

    def reset(self) -> None:
        """默认无需实现。"""


class CsvPoseProvider(PoseProvider):
    """从 CSV（LIO-SAM / FAST-LIO 等）插值位姿。"""

    required_columns = ["timestamp", "x", "y", "z", "qx", "qy", "qz", "qw"]

    def __init__(self, csv_path: str, interp: str = "slerp") -> None:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"pose csv {path} 不存在。")
        df = pd.read_csv(path)
        missing = [c for c in self.required_columns if c not in df.columns]
        if missing:
            raise ValueError(f"CSV 缺少列: {missing}")
        df = df.sort_values("timestamp").reset_index(drop=True)
        self.timestamps = df["timestamp"].to_numpy(dtype=np.float64)
        self.translations = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
        self.quaternions = df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64)
        self.interp = interp

    def get_pose(self, timestamp: float, frame: PointCloudFrame) -> np.ndarray:
        if timestamp <= self.timestamps[0]:
            return _pose_matrix(self.translations[0], self.quaternions[0])
        if timestamp >= self.timestamps[-1]:
            return _pose_matrix(self.translations[-1], self.quaternions[-1])
        idx = np.searchsorted(self.timestamps, timestamp)
        t0, t1 = self.timestamps[idx - 1], self.timestamps[idx]
        ratio = (timestamp - t0) / max(t1 - t0, 1e-6)
        trans = (1 - ratio) * self.translations[idx - 1] + ratio * self.translations[idx]
        quat = self._slerp(self.quaternions[idx - 1], self.quaternions[idx], ratio)
        return _pose_matrix(trans, quat)

    def _slerp(self, q0: np.ndarray, q1: np.ndarray, ratio: float) -> np.ndarray:
        if self.interp != "slerp":
            return (1 - ratio) * q0 + ratio * q1
        key_rots = Rotation.from_quat(np.vstack([q0, q1]))
        slerp = Slerp([0.0, 1.0], key_rots)
        return slerp([ratio]).as_quat()[0]


class ICPRelativePoseProvider(PoseProvider):
    """基于 Open3D ICP 的增量位姿估计。"""

    def __init__(
        self,
        max_correspondence_distance: float = 0.5,
        voxel_size: float = 0.2,
        initial_pose: Optional[np.ndarray] = None,
    ) -> None:
        self.max_corr = max_correspondence_distance
        self.voxel_size = voxel_size
        self.current_pose = initial_pose if initial_pose is not None else np.eye(4)
        self.prev_frame: Optional[PointCloudFrame] = None

    def reset(self) -> None:
        self.prev_frame = None
        self.current_pose = np.eye(4)

    def get_pose(self, timestamp: float, frame: PointCloudFrame) -> np.ndarray:
        if self.prev_frame is None:
            self.prev_frame = frame
            return self.current_pose

        source = frame.to_o3d()
        target = self.prev_frame.to_o3d()
        if self.voxel_size > 0:
            source = source.voxel_down_sample(self.voxel_size)
            target = target.voxel_down_sample(self.voxel_size)

        if target.has_normals():
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
        else:
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()

        reg = o3d.pipelines.registration.registration_icp(
            source,
            target,
            self.max_corr,
            np.eye(4),
            estimation,
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
        )

        self.current_pose = self.current_pose @ reg.transformation
        self.prev_frame = frame
        return self.current_pose


class RosbagPoseProvider(PoseProvider):
    """从 rosbag2 / rosbag1 读取 LIO-SAM 里程计。"""

    def __init__(self, bag_path: str, topic: str) -> None:
        self.timestamps: List[float] = []
        self.translations: List[np.ndarray] = []
        self.quaternions: List[np.ndarray] = []
        self._load_bag(bag_path, topic)

    def _load_bag(self, bag_path: str, topic: str) -> None:
        try:
            from rosbags.highlevel import AnyReader
        except ImportError as exc:
            raise ImportError("需要安装 rosbags 才能从 rosbag 解析位姿。") from exc

        bag = Path(bag_path)
        if not bag.exists():
            raise FileNotFoundError(f"rosbag {bag} 不存在。")

        with AnyReader([bag]) as reader:
            connections = [c for c in reader.connections if c.topic == topic]
            if not connections:
                raise ValueError(f"rosbag 中未找到话题 {topic}")
            for connection, timestamp, rawdata in reader.messages(connections=connections):
                msg = reader.deserialize(rawdata, connection.msgtype)
                pose = msg.pose.pose
                self.timestamps.append(timestamp * 1e-9)
                self.translations.append(
                    np.array([pose.position.x, pose.position.y, pose.position.z], dtype=np.float64)
                )
                self.quaternions.append(
                    np.array(
                        [
                            pose.orientation.x,
                            pose.orientation.y,
                            pose.orientation.z,
                            pose.orientation.w,
                        ],
                        dtype=np.float64,
                    )
                )

        if not self.timestamps:
            raise RuntimeError("未从 rosbag 读取到任何位姿数据。")

        order = np.argsort(self.timestamps)
        self.timestamps = np.asarray(self.timestamps)[order]
        self.translations = np.asarray(self.translations)[order]
        self.quaternions = np.asarray(self.quaternions)[order]

    def get_pose(self, timestamp: float, frame: PointCloudFrame) -> np.ndarray:
        # 直接复用 CSV 插值逻辑
        if timestamp <= self.timestamps[0]:
            return _pose_matrix(self.translations[0], self.quaternions[0])
        if timestamp >= self.timestamps[-1]:
            return _pose_matrix(self.translations[-1], self.quaternions[-1])
        idx = np.searchsorted(self.timestamps, timestamp)
        t0, t1 = self.timestamps[idx - 1], self.timestamps[idx]
        ratio = (timestamp - t0) / max(t1 - t0, 1e-6)
        trans = (1 - ratio) * self.translations[idx - 1] + ratio * self.translations[idx]
        key_rots = Rotation.from_quat(
            np.vstack([self.quaternions[idx - 1], self.quaternions[idx]])
        )
        slerp = Slerp([0.0, 1.0], key_rots)
        quat = slerp([ratio]).as_quat()[0]
        return _pose_matrix(trans, quat)


def create_pose_provider(
    cfg: SLAMConfig,
    pose_csv: Optional[str] = None,
    rosbag_path: Optional[str] = None,
) -> PoseProvider:
    mode = cfg.pose_source.lower()
    if mode == "csv":
        if not pose_csv:
            raise ValueError("pose_source=csv 需要提供 pose_csv 路径。")
        return CsvPoseProvider(pose_csv, cfg.pose_interp)
    if mode == "rosbag":
        if not rosbag_path:
            raise ValueError("pose_source=rosbag 需要 rosbag_path。")
        return RosbagPoseProvider(rosbag_path, cfg.lio_sam_topic)
    if mode == "icp":
        return ICPRelativePoseProvider(initial_pose=_pose_from_tuple(cfg.initial_pose))
    raise ValueError(f"未知的 pose_source: {cfg.pose_source}")
