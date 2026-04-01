Fast-Geo-DBSCAN

一个针对城市尺度经纬度点集的 DBSCAN 实现。

这个仓库最开始是想解决一个很具体的问题：如果直接用 haversine 距离去跑传统 DBSCAN，数据量一上来，邻域查询会越来越慢。对“附近的人”、打点聚合、热力图这类场景来说，这个成本不太能接受。

这里的做法比较直接：

- 先把经纬度投影到本地米制平面
- 用 `scipy.spatial.cKDTree` 做批量邻域粗筛
- 再用 Haversine 距离做一次精筛
- 最后在内存里完成 DBSCAN 的簇扩展

这样做的目的不是换一个更新潮的算法，而是尽量把 Python 层的逐点邻域查询拿掉。

---

实现思路

```text
输入坐标 [lon, lat]
    -> 投影到本地平面
    -> cKDTree 范围查询
    -> Haversine 精筛
    -> DBSCAN BFS 扩展
    -> 输出标签
```

主路径里实际用到的是 `cKDTree + Haversine`。前面试过把 R-tree 也放进来，但在 Python 里逐点调索引的开销并不划算，所以最后保留了更适合批量查询的实现。

---

和传统做法的区别

| 项目 | 传统 DBSCAN | 这里的实现 |
|------|-------------|------------|
| 邻域查询 | 每个点都扫描全量候选 | `cKDTree.query_ball_point` 批量查询 |
| 距离计算 | 直接做大量 Haversine | 先粗筛，再精筛 |
| 复杂度 | O(n²) | 接近 O(n·log n) |
| 聚类阶段 | 查询和扩展交织 | 先算邻域，再做 BFS |

---

测试结果

测试环境：Python 3.14 / Windows AMD64 / 16GB RAM  
测试参数：`eps_meters=500`，`min_samples=5`

10,000 个模拟 LBS 点上的结果：

| 算法 | 10,000 点耗时 | 聚类结果 |
|------|---------------|----------|
| sklearn DBSCAN (`brute` + `haversine`) | 1.524s | 100 簇 / 1,643 噪声点 |
| FastGeoDBSCAN | 1.132s | 100 簇 / 1,643 噪声点 |

```text
FastGeoDBSCAN  [█████████████████████       ] 1.13s
sklearn brute  [████████████████████████████] 1.52s
speedup        1.35x
```

扩展性测试：

| 数据规模 | 耗时 (s) | 簇数 | 噪声点 | 吞吐量 |
|----------|----------|------|--------|--------|
| 1,000 | 0.017 | 5 | 284 | 60,060 pts/s |
| 5,000 | 0.291 | 26 | 1,298 | 17,191 pts/s |
| 10,000 | 1.130 | 100 | 1,643 | 8,848 pts/s |
| 30,000 | 9.992 | 102 | 1,705 | 3,002 pts/s |

当前版本在 16GB 内存机器上可以稳定跑完这些测试。30k 以上如果继续放大数据，比较稳妥的做法还是先按网格或区域切分。

---

快速开始

```bash
pip install -r requirements.txt
```

```python
import numpy as np
from geo_dbscan import FastGeoDBSCAN

coordinates = np.array([
    [116.397128, 39.916527],
    [116.397000, 39.916600],
    [116.407526, 39.904030],
    [116.416357, 39.928353],
    [121.473701, 31.230416],
])

model = FastGeoDBSCAN(eps_meters=500, min_samples=2)
labels = model.fit_predict(coordinates)

print(labels)
print(model.n_clusters_, model.n_noise_)
```

---

项目结构

```text
Fast-Geo-DBSCAN/
├── geo_dbscan/
│   ├── __init__.py
│   └── core.py
├── benchmark.py
├── requirements.txt
└── README.md
```

---

实现细节

1. 投影

先按数据集平均纬度做一次等距矩形投影，把经纬度转换成近似的米制坐标。这个近似在城市尺度下够用，适合拿来做粗筛。

2. 邻域查询

真正影响速度的是“如何找附近点”，不是 DBSCAN 这几个状态转移本身。这里把邻域查询交给 `cKDTree`，这样大部分工作都在底层 C 实现里完成。

3. 精筛

投影坐标只能用于近似筛选，不能直接当成真实距离。候选点拿出来以后，还会再走一次 Haversine，避免把边界附近的点误判进去。

4. 簇扩展

邻域先算好，后面只做 BFS。这样聚类阶段比较简单，也更容易看清每一步在干什么。

---

局限性

- 这个版本更适合城市尺度数据，不适合直接拿去处理跨洲范围点集
- 点特别密的时候，邻域缓存本身也会占不少内存
- 如果要做持续流式更新，还需要再补增量索引或分片策略

---

License

MIT License
