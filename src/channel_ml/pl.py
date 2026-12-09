"""persistence landscape(PL) 계산과 격자 특징.

λk(t) = 각 t에서 텐트 값 min(t-b, d-t)(0 미만은 0)을 크기순으로 줄 세운 k번째 값(= persistence/2 정의; GUDHI는 ×√2 관례).
t = 알파 값의 부호 있는 제곱근(Å). 격자 특징 = 실제 Å 격자의 λ 값.
"""
import numpy as np

COMMON_GRID = np.round(np.arange(-4.0, 8.0 + 1e-9, 0.1), 10)       # EDA 그림용 공통 격자(0.1 Å)
FINE = dict(h0=(-4.0, 3.0), h1=(-3.0, 6.0), h2=(-2.0, 6.0))      # 튜닝용 미세 격자 범위(0.25 Å 간격에서 부분 선택)
DIMS = ("h0", "h1", "h2")


def landscape_layers(dg, t, k=1):
    """persistence diagram dg((m,2) birth/death)의 λ1..λk를 격자 t에서 계산. 반환 (k, len(t))."""
    out = np.zeros((k, len(t)))
    if dg is None or len(dg) == 0:
        return out
    tent = np.clip(np.minimum(t[None, :] - dg[:, 0][:, None], dg[:, 1][:, None] - t[None, :]), 0, None)
    s = -np.sort(-tent, axis=0)[:k]
    out[: len(s)] = s
    return out


def lambda1_curves(diagrams, t=COMMON_GRID):
    """(n, 3, len(t)): 샘플마다 H0/H1/H2의 λ1 곡선."""
    n = len(diagrams[0])
    L = np.zeros((n, 3, len(t)), dtype=np.float32)
    for dim in range(3):
        for i in range(n):
            L[i, dim] = landscape_layers(diagrams[dim][i], t, 1)[0]
    return L


class Bank:
    """미세 격자에서 λ1~λ3 곡선을 한 번 계산해 두고, 튜닝이 고른 (층 수, 차원별 구간, 간격)으로 특징 행렬을 만든다."""

    def __init__(self, diagrams):
        self.t, self.F = {}, {}
        for dim, key in enumerate(DIMS):
            lo, hi = FINE[key]
            self.t[key] = np.arange(lo, hi + 1e-9, 0.25)
            self.F[key] = np.stack([landscape_layers(g, self.t[key], 3) for g in diagrams[dim]]).astype(np.float32)   # (n, 3, T)
        self.cache = {}

    def mat(self, g):
        """g = dict(layers=1..3, step, h0=(lo,hi)|None, h1=..., h2=...)"""
        key = (g["layers"], g["step"], g["h0"], g["h1"], g["h2"])
        if key not in self.cache:
            parts = []
            for dkey in DIMS:
                r = g[dkey]
                if r is None:
                    continue
                want = np.arange(r[0], r[1] + 1e-9, g["step"])
                ii = [int(np.argmin(np.abs(self.t[dkey] - w))) for w in want]
                parts.append(self.F[dkey][:, :g["layers"], :][:, :, ii].reshape(len(self.F[dkey]), -1))
            self.cache[key] = np.concatenate(parts, axis=1)
        return self.cache[key]
