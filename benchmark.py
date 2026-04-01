"""
===============================================================================
  FastGeoDBSCAN 性能基准测试
  对比对象: sklearn.cluster.DBSCAN (metric='haversine', algorithm='brute')
===============================================================================

用法:
    pip install -r requirements.txt
    python benchmark.py
"""

import os
import platform
import sys
import time
from typing import Tuple

import numpy as np
from sklearn.cluster import DBSCAN as SklearnDBSCAN

from geo_dbscan import FastGeoDBSCAN

# 启用 Windows 终端 ANSI 颜色支持
if platform.system() == "Windows":
    os.system("")

class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    RESET = '\033[0m'
    BOLD = '\033[1m'


def colorize(text: str, color: str) -> str:
    """为文本添加 ANSI 颜色，便于控制输出风格。"""
    return f"{color}{text}{Colors.RESET}"


def make_bar(value: float, max_value: float, width: int = 28) -> str:
    """按固定宽度生成条形图，避免终端中出现错位。"""
    if max_value <= 0:
        filled = 0
    else:
        filled = max(1, min(width, round(width * value / max_value)))
    return "█" * filled + " " * (width - filled)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

_EARTH_RADIUS_M: float = 6_371_000.0
_N_POINTS: int = 10_000
_EPS_METERS: float = 500.0
_MIN_SAMPLES: int = 5


# ---------------------------------------------------------------------------
# 数据生成
# ---------------------------------------------------------------------------

def generate_city_points(
    n_points: int,
    center: Tuple[float, float] = (116.397128, 39.916527),
    spread_km: float = 10.0,
    n_hotspots: int = 8,
    seed: int = 42,
) -> np.ndarray:
    """
    模拟城市级 LBS 人群分布数据。

    生成策略:
        · 70% 聚集在 n_hotspots 个热点（商圈 / 地铁站 / 写字楼）
        · 30% 均匀散布（随机路人 / 外围用户）

    返回:
        np.ndarray, shape=(n_points, 2)，每行 [longitude, latitude]
    """
    rng = np.random.default_rng(seed)
    lon_c, lat_c = center
    deg_spread = spread_km / 111.32

    hotspot_centers = rng.normal(
        loc=[lon_c, lat_c],
        scale=[deg_spread * 0.4, deg_spread * 0.4],
        size=(n_hotspots, 2),
    )

    n_clustered = int(n_points * 0.7)
    n_random = n_points - n_clustered

    clustered = np.array([
        rng.normal(loc=hotspot_centers[rng.integers(0, n_hotspots)], scale=0.002)
        for _ in range(n_clustered)
    ])

    scattered = rng.normal(
        loc=[lon_c, lat_c],
        scale=[deg_spread, deg_spread],
        size=(n_random, 2),
    )

    return np.vstack([clustered, scattered])


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def print_header(n_points: int) -> None:
    print()
    print(colorize("=" * 72, Colors.CYAN))
    print(colorize("FastGeoDBSCAN 性能基准测试", Colors.BOLD))
    print(colorize("-" * 72, Colors.CYAN))
    print(f"{'Python':<16}: {sys.version.split()[0]}")
    print(f"{'Platform':<16}: {platform.system()} {platform.machine()}")
    print(f"{'数据规模':<16}: {n_points:,}")
    print(f"{'聚类半径':<16}: {_EPS_METERS:.0f} m")
    print(f"{'最小样本数':<16}: {_MIN_SAMPLES}")
    print(colorize("=" * 72, Colors.CYAN))
    print()


def run_benchmark() -> None:
    """执行基准测试：FastGeoDBSCAN vs sklearn DBSCAN (brute haversine)。"""

    print_header(_N_POINTS)

    print(colorize("[数据] 正在生成模拟坐标 ...", Colors.YELLOW))
    coords = generate_city_points(_N_POINTS)
    print(colorize(f"[数据] 已生成 {_N_POINTS:,} 个城市 LBS 模拟打点", Colors.GREEN))
    print()

    # ================================================================
    # 阶段 1: FastGeoDBSCAN
    # ================================================================
    print(colorize("[1/2] FastGeoDBSCAN", Colors.BOLD))
    print("      cKDTree + Haversine")

    model_fast = FastGeoDBSCAN(eps_meters=_EPS_METERS, min_samples=_MIN_SAMPLES)
    t0 = time.perf_counter()
    labels_fast = model_fast.fit_predict(coords)
    t_fast = time.perf_counter() - t0
    labels_fast = np.array(labels_fast)

    n_clusters_fast = model_fast.n_clusters_
    n_noise_fast = model_fast.n_noise_
    print(colorize(f"      完成，耗时 {t_fast:.4f}s", Colors.GREEN))
    print()

    # ================================================================
    # 阶段 2: sklearn DBSCAN (brute + haversine)
    # ================================================================
    print(colorize("[2/2] sklearn DBSCAN", Colors.BOLD))
    print("      algorithm='brute', metric='haversine'")

    # sklearn haversine 要求: 弧度制, [lat, lon] 格式, eps 为弧度
    coords_sklearn = np.radians(coords[:, ::-1])
    eps_rad = _EPS_METERS / _EARTH_RADIUS_M

    sklearn_model = SklearnDBSCAN(
        eps=eps_rad,
        min_samples=_MIN_SAMPLES,
        metric="haversine",
        algorithm="brute",
    )
    t0 = time.perf_counter()
    labels_sklearn = sklearn_model.fit_predict(coords_sklearn)
    t_sklearn = time.perf_counter() - t0

    n_clusters_sklearn = len(set(labels_sklearn)) - (1 if -1 in labels_sklearn else 0)
    n_noise_sklearn = int(np.sum(labels_sklearn == -1))
    print(colorize(f"      完成，耗时 {t_sklearn:.4f}s", Colors.GREEN))
    print()

    # ================================================================
    # 结果对比
    # ================================================================
    speedup = t_sklearn / t_fast if t_fast > 0 else float("inf")

    print(colorize("-" * 72, Colors.CYAN))
    print(colorize("结果对比", Colors.BOLD))
    print(f"{'指标':<18}{'FastGeoDBSCAN':>18}{'sklearn brute':>18}")
    print("-" * 54)
    print(f"{'发现簇数':<18}{n_clusters_fast:>18}{n_clusters_sklearn:>18}")
    print(f"{'噪声点数':<18}{n_noise_fast:>18,}{n_noise_sklearn:>18,}")
    print(f"{'耗时':<18}{f'{t_fast:.4f}s':>18}{f'{t_sklearn:.4f}s':>18}")
    print(f"{'加速比':<18}{f'{speedup:.2f}x':>18}{'-':>18}")
    print(colorize("-" * 72, Colors.CYAN))
    print()

    # ================================================================
    # 可视化加速比
    # ================================================================
    bar_width = 28
    max_time = max(t_fast, t_sklearn)
    fast_bar = make_bar(t_fast, max_time, width=bar_width)
    sklearn_bar = make_bar(t_sklearn, max_time, width=bar_width)

    print(colorize("性能可视化", Colors.BOLD))
    print(
        f"{'FastGeoDBSCAN':<16} | "
        f"{colorize(fast_bar, Colors.GREEN)} | {t_fast:>7.4f}s"
    )
    print(
        f"{'sklearn brute':<16} | "
        f"{colorize(sklearn_bar, Colors.RED)} | {t_sklearn:>7.4f}s"
    )
    print(colorize(f"结论: FastGeoDBSCAN / sklearn brute = {speedup:.2f}x", Colors.YELLOW))
    print()

    # ================================================================
    # 扩展性测试 (仅 FastGeoDBSCAN)
    # ================================================================
    print(colorize("扩展性测试", Colors.BOLD))
    print(
        f"{'数据规模':>10} | {'耗时 (s)':>10} | {'簇数':>6} | "
        f"{'噪声点':>8} | {'吞吐量':>12}"
    )
    print("-" * 60)

    for n in [1_000, 5_000, 10_000, 30_000]:
        data = generate_city_points(n)
        model = FastGeoDBSCAN(eps_meters=_EPS_METERS, min_samples=_MIN_SAMPLES)
        t0 = time.perf_counter()
        model.fit_predict(data)
        t = time.perf_counter() - t0
        throughput = n / t if t > 0 else float("inf")
        print(
            f"{n:>10,} | "
            f"{colorize(f'{t:>10.4f}', Colors.GREEN)} | "
            f"{model.n_clusters_:>6} | "
            f"{model.n_noise_:>8,} | "
            f"{colorize(f'{throughput:>10,.0f}/s', Colors.BLUE)}"
        )

    print()
    print(colorize("测试完成。", Colors.GREEN))
    print()


if __name__ == "__main__":
    run_benchmark()
