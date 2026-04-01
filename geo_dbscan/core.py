"""针对城市尺度经纬度点集的 DBSCAN 实现。"""

import math
from collections import deque
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

_EARTH_RADIUS_M: float = 6_371_000.0
_METERS_PER_DEG_LAT: float = 111_320.0

# 城市尺度下投影误差很小，这里把粗筛半径略微放大，避免漏掉边界点。
_PROJECTION_SAFETY_FACTOR: float = 1.005

def _haversine_vectorized(
    lon1: float,
    lat1: float,
    lons: np.ndarray,
    lats: np.ndarray,
) -> np.ndarray:
    """计算一个点到一批点的 Haversine 距离。"""
    rlat1 = np.radians(lat1)
    rlats = np.radians(lats)
    dlat = rlats - rlat1
    dlon = np.radians(lons - lon1)

    a = np.sin(dlat * 0.5) ** 2 + np.cos(rlat1) * np.cos(rlats) * np.sin(dlon * 0.5) ** 2
    return 2.0 * _EARTH_RADIUS_M * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))
class FastGeoDBSCAN:
    """使用投影粗筛 + Haversine 精筛的地理 DBSCAN。"""

    _UNVISITED: int = -2
    _NOISE: int = -1

    def __init__(self, eps_meters: float = 500.0, min_samples: int = 5) -> None:
        if eps_meters <= 0:
            raise ValueError(f"eps_meters 必须为正数，当前值: {eps_meters}")
        if min_samples < 1:
            raise ValueError(f"min_samples 必须 >= 1，当前值: {min_samples}")

        self.eps_meters: float = eps_meters
        self.min_samples: int = min_samples

        self.labels_: Optional[np.ndarray] = None
        self.n_clusters_: int = 0
        self.n_noise_: int = 0
        self.kdtree_: Optional[cKDTree] = None

    @staticmethod
    def _project(coords: np.ndarray) -> np.ndarray:
        """把经纬度投影到本地平面坐标。"""
        ref_lat_rad = math.radians(np.mean(coords[:, 1]))
        cos_ref = math.cos(ref_lat_rad)

        projected = np.empty_like(coords)
        projected[:, 0] = coords[:, 0] * (cos_ref * _METERS_PER_DEG_LAT)
        projected[:, 1] = coords[:, 1] * _METERS_PER_DEG_LAT

        return projected
    @staticmethod
    def _build_kdtree(projected: np.ndarray) -> cKDTree:
        """构建用于批量邻域查询的 KD-tree。"""
        return cKDTree(projected, leafsize=32)

    def _compute_neighborhoods(
        self,
        coords: np.ndarray,
        projected: np.ndarray,
        kdtree: cKDTree,
    ) -> tuple[list[list[int]], np.ndarray]:
        """先批量粗筛，再用 Haversine 精筛。"""
        n = len(coords)
        eps = self.eps_meters
        min_s = self.min_samples

        coarse_r = eps * _PROJECTION_SAFETY_FACTOR
        coarse_nbs = kdtree.query_ball_point(projected, r=coarse_r, workers=1)

        neighborhoods: list[list[int]] = [[] for _ in range(n)]
        core_mask = np.zeros(n, dtype=np.bool_)

        for i in range(n):
            cands_list = coarse_nbs[i]

            if len(cands_list) < min_s:
                neighborhoods[i] = list(cands_list)
                core_mask[i] = False
                continue

            cands = np.asarray(cands_list, dtype=np.intp)
            dists = _haversine_vectorized(
                coords[i, 0], coords[i, 1],
                coords[cands, 0], coords[cands, 1],
            )
            nbs = cands[dists <= eps]
            neighborhoods[i] = nbs.tolist()
            core_mask[i] = len(neighborhoods[i]) >= min_s

        return neighborhoods, core_mask

    @staticmethod
    def _cluster(
        n: int,
        neighborhoods: list[list[int]],
        core_mask: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        """根据邻域信息做一次标准的 DBSCAN 扩展。"""
        UNVISITED = -2
        NOISE = -1

        labels = np.full(n, UNVISITED, dtype=np.int32)
        cluster_id: int = 0

        for i in range(n):
            if labels[i] != UNVISITED:
                continue

            if not core_mask[i]:
                labels[i] = NOISE
                continue

            labels[i] = cluster_id
            queue: deque = deque()

            for nb in neighborhoods[i]:
                if nb != i and labels[nb] < 0:
                    queue.append(nb)

            while queue:
                j = queue.popleft()

                if labels[j] == NOISE:
                    labels[j] = cluster_id
                    continue

                if labels[j] != UNVISITED:
                    continue

                labels[j] = cluster_id

                if core_mask[j]:
                    for k in neighborhoods[j]:
                        if labels[k] < 0:
                            queue.append(k)

            cluster_id += 1

        return labels, cluster_id

    def fit_predict(self, coordinates: np.ndarray) -> list[int]:
        """输入 `[lon, lat]` 数组，返回每个点的簇标签。"""
        coordinates = np.asarray(coordinates, dtype=np.float64)

        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError(
                f"coordinates 必须为 shape=(n, 2)，当前: {coordinates.shape}"
            )

        n = len(coordinates)
        if n == 0:
            self.labels_ = np.array([], dtype=np.int32)
            self.n_clusters_ = 0
            self.n_noise_ = 0
            return []

        projected = self._project(coordinates)
        self.kdtree_ = self._build_kdtree(projected)
        neighborhoods, core_mask = self._compute_neighborhoods(
            coordinates, projected, self.kdtree_,
        )
        del projected
        labels, cluster_id = self._cluster(n, neighborhoods, core_mask)

        self.labels_ = labels
        self.n_clusters_ = cluster_id
        self.n_noise_ = int(np.sum(labels == self._NOISE))

        return labels.tolist()

    def __repr__(self) -> str:
        return (
            f"FastGeoDBSCAN(eps_meters={self.eps_meters}, "
            f"min_samples={self.min_samples})"
        )
