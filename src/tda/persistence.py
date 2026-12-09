"""GUDHI 기반 persistence homology 계산 및 벡터화.

point cloud -> Alpha complex -> persistence diagram -> (persistence image / landscape / betti curve)
"""
from __future__ import annotations

import numpy as np
import gudhi
from gudhi.representations import PersistenceImage, Landscape, BettiCurve


def compute_persistence(points: np.ndarray, max_dim: int = 2, weights: np.ndarray | None = None, check_infinite: bool = False):
    """Alpha complex(가중치가 있으면 weighted alpha complex)를 만들고 persistence diagram을 계산.

    weights는 GUDHI 컨벤션에 따라 "제곱 반지름 오프셋"으로 해석된다. 잔기 반지름(Å)의
    제곱을 넣으면, 부피가 큰 아미노산으로 치환된 지점일수록 국소 위상(루프/공동)이
    실제로 좁아지거나 넓어지는 효과를 근사적으로 재현한다 (element-specific PH).

    Returns
    -------
    dict[int, np.ndarray]
        차원(0,1,2)별 (birth, death) 쌍 배열. death=inf인 무한 지속 쌍은 제외.
    """
    if weights is not None:
        alpha = gudhi.AlphaComplex(points=points, weights=weights)
    else:
        alpha = gudhi.AlphaComplex(points=points)
    simplex_tree = alpha.create_simplex_tree()
    simplex_tree.compute_persistence()

    def _to_scale(v: float) -> float:
        # 비가중 AlphaComplex는 squared distance 필트레이션이라 sqrt로 실제 거리 스케일로 변환.
        # weighted(power distance) 필트레이션은 음수가 될 수 있어 signed-sqrt로 부호를 보존.
        return np.sqrt(v) if v >= 0 else -np.sqrt(-v)

    diagrams: dict[int, list[tuple[float, float]]] = {d: [] for d in range(max_dim + 1)}
    n_inf = {d: 0 for d in range(max_dim + 1)}
    for dim, (birth, death) in simplex_tree.persistence():
        if dim > max_dim:
            continue
        if np.isinf(death):
            n_inf[dim] += 1
            continue
        diagrams[dim].append((_to_scale(birth), _to_scale(death)))
    if check_infinite:
        # 완전한 filtration의 무한 바: H0에 정확히 1개(제거 = reduced homology), H1·H2에는 없어야 한다.
        if n_inf[0] != 1 or any(n_inf[d] for d in range(1, max_dim + 1)):
            raise ValueError(f"무한 바 개수 이상: {n_inf}")

    return {d: np.asarray(v, dtype=np.float64).reshape(-1, 2) for d, v in diagrams.items()}


def vectorize_persistence_image(
    diagram: np.ndarray, resolution=(20, 20), bandwidth: float = 1.0
) -> np.ndarray:
    if diagram.shape[0] == 0:
        return np.zeros(resolution[0] * resolution[1])
    pi = PersistenceImage(resolution=resolution, bandwidth=bandwidth)
    return pi.fit_transform([diagram])[0]


def vectorize_landscape(diagram: np.ndarray, num_landscapes: int = 3, resolution: int = 100) -> np.ndarray:
    if diagram.shape[0] == 0:
        return np.zeros(num_landscapes * resolution)
    ls = Landscape(num_landscapes=num_landscapes, resolution=resolution)
    return ls.fit_transform([diagram])[0]


def vectorize_betti_curve(diagram: np.ndarray, resolution: int = 100) -> np.ndarray:
    if diagram.shape[0] == 0:
        return np.zeros(resolution)
    bc = BettiCurve(resolution=resolution)
    return bc.fit_transform([diagram])[0]


def landscape_vector(
    diagrams: dict[int, np.ndarray], max_dim: int = 2, num_landscapes: int = 3, resolution: int = 50
) -> np.ndarray:
    """H0/H1/H2 각각의 persistence landscape를 뽑아 이어붙인 벡터.

    summary_stats(15차원, count/persistence 통계)보다 훨씬 저해상도 압축이 덜 된
    표현이라, diagram의 형태 정보를 더 많이 보존한다.
    """
    vecs = [
        vectorize_landscape(diagrams[d], num_landscapes=num_landscapes, resolution=resolution)
        for d in range(max_dim + 1)
    ]
    return np.concatenate(vecs)


def alpha_sphere_stats(
    points: np.ndarray, center_coord: np.ndarray, weights: np.ndarray | None = None,
    radius_range: tuple[float, float] = (3.0, 6.2),
) -> np.ndarray:
    """fpocket 스타일 "전통적" 단일 스케일 baseline. Alpha complex는 우리 PH와 똑같이 만들되,
    persistence(다중스케일 추적) 없이 3-simplex(사면체 = alpha sphere)들의 반지름만 본다 —
    fpocket이 포켓 판정에 쓰는 반지름 범위(약 3~6.2A)에 드는 것만 "포켓형 빈 구"로 센다.

    Returns
    -------
    np.ndarray: [sphere_count, mean_sphere_radius, total_sphere_volume, n_points, dist_center_to_centroid]
    """
    if weights is not None:
        alpha = gudhi.AlphaComplex(points=points, weights=weights)
    else:
        alpha = gudhi.AlphaComplex(points=points)
    simplex_tree = alpha.create_simplex_tree()

    radii = []
    for simplex, filt in simplex_tree.get_simplices():
        if len(simplex) != 4:  # 3-simplex(사면체) = alpha sphere
            continue
        r = np.sqrt(filt) if filt >= 0 else -np.sqrt(-filt)
        if radius_range[0] <= r <= radius_range[1]:
            radii.append(r)

    sphere_count = len(radii)
    mean_radius = float(np.mean(radii)) if radii else 0.0
    total_volume = float(sum((4 / 3) * np.pi * r ** 3 for r in radii))
    centroid = points.mean(axis=0)
    dist_center = float(np.linalg.norm(center_coord - centroid))

    return np.array([sphere_count, mean_radius, total_volume, len(points), dist_center], dtype=np.float64)


def persistence_entropy(diagram: np.ndarray) -> float:
    """Persistence entropy (Atienza et al.): lifetime 분포가 얼마나 고르게 퍼져있는지.

    지속시간(lifetime) 하나가 압도적이면 낮고(0에 가까움), 여러 특징이 비슷한
    비중으로 존재하면 높다. summary_stats의 4개 통계와 상호보완적인 정보를 줌.
    """
    if diagram.shape[0] == 0:
        return 0.0
    life = diagram[:, 1] - diagram[:, 0]
    total = life.sum()
    if total <= 0:
        return 0.0
    p = life / total
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def summary_stats(diagram: np.ndarray) -> dict[str, float]:
    """해석가능성 보고용 간단 통계 (persistence = death - birth)."""
    if diagram.shape[0] == 0:
        return {"count": 0, "max_persistence": 0.0, "mean_persistence": 0.0, "total_persistence": 0.0, "entropy": 0.0}
    persistence = diagram[:, 1] - diagram[:, 0]
    return {
        "count": int(diagram.shape[0]),
        "max_persistence": float(persistence.max()),
        "mean_persistence": float(persistence.mean()),
        "total_persistence": float(persistence.sum()),
        "entropy": persistence_entropy(diagram),
    }
