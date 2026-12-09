"""국소 좌표 특징(비위상 국소 환경 기술자): 변이 Cα 기준 국소 좌표계에서 가까운 순 K개 Cα의 (x, y, z).

 - 국소 좌표계: 원점 = 변이 잔기 Cα, 같은 사슬의 앞뒤 잔기(±1, 안 되면 ±2, ±3) Cα로 축을 정한다.
     e1 = (x_{i+k} - x_{i-k}) 정규화,  e2 = ((x_{i-k} - x_i) + (x_{i+k} - x_i))에서 e1 성분을 뺀 뒤 정규화,  e3 = e1 x e2.
   앞뒤 잔기가 구조에 없으면 그 위치의 좌표 특징은 결측(NaN, XGBoost가 처리).
 - 조립체 전체에서 18 Å 이내 가까운 순 K개(자기 자신 제외, 다른 서브유닛 포함)의 국소 좌표를 거리 순으로 나열 -> 3K개. K개 미만이면 NaN.
 - 같은 위치의 변이는 값이 같다(변이 잔기 자신은 점군에 들어가지 않는다).
"base" 특징 = [vanilla 5개, 좌표 3K개]. 이 모듈의 함수는 섭동 좌표를 받아도 같은 방식으로 계산한다(이웃은 주어진 좌표에서 다시 고른다).
"""
import pathlib
import sys

import numpy as np

SRC = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC)); sys.path.insert(0, str(SRC / "experiments"))
from channel_ml import data as D  # noqa: E402
from tda.assembly import load_assembly  # noqa: E402

RADIUS = 18.0
K_DEFAULT = 37


def load_structure(name):
    """(coords (N,3), aa (N,), ci_of {잔기 번호: 기준 사슬 인덱스}, copy (N,), res (N,))."""
    if name == "Kir2.1":
        S = D._kir_structure()
        return S["xyz"], S["aa"], S["idx"], S["copy"], S["res"]
    import robustness_gnm as rg
    cfg = rg.GENE_CONFIG[name]; path = rg.RAW_DIR / f"{cfg['pdb']}.{cfg.get('ext', 'pdb')}"
    if cfg["mode"] == "assembly":
        explicit = list(cfg["explicit_chains"]) if cfg["explicit_chains"] else None
        asm = load_assembly(path, cfg["ref_chain"], explicit); center = cfg["ref_chain"] if explicit else f"{cfg['ref_chain']}0"
    else:
        asm = load_assembly(path, cfg["chain"], [cfg["chain"]]); center = cfg["chain"]
    copy = np.array([a[0] for a in asm]); res = np.array([a[1] for a in asm]); aa = np.array([a[2] for a in asm]); xyz = np.stack([a[3] for a in asm])
    return xyz, aa, {r: i for i, (c, r) in enumerate(zip(copy, res)) if c == center}, copy, res


def frame(coords, ci_of, pos):
    for off in (1, 2, 3):
        if pos - off in ci_of and pos + off in ci_of:
            a, c, b = coords[ci_of[pos - off]], coords[ci_of[pos]], coords[ci_of[pos + off]]
            e1 = b - a; e1 = e1 / np.linalg.norm(e1)
            v = (a - c) + (b - c); v = v - (v @ e1) * e1
            if np.linalg.norm(v) < 1e-6:
                continue
            e2 = v / np.linalg.norm(v)
            return np.stack([e1, e2, np.cross(e1, e2)])
    return None


def coord_table(coords, ci_of, upos, K=K_DEFAULT):
    """위치별 (K, 3) 국소 좌표(주어진 좌표에서 이웃을 다시 고른다)."""
    out = {}
    for p in upos:
        ci = ci_of[p]; f = np.full((K, 3), np.nan); R = frame(coords, ci_of, p)
        if R is not None:
            dd = np.linalg.norm(coords - coords[ci], axis=1); o = np.argsort(dd); nb = o[(o != ci) & (dd[o] <= RADIUS)][:K]
            f[: len(nb)] = (coords[nb] - coords[ci]) @ R.T
        out[p] = f
    return out


def coord_matrix(pos, coords, ci_of, K=K_DEFAULT):
    """변이별 (n, 3K) 좌표 특징 행렬(pos = 변이마다의 잔기 번호)."""
    upos = sorted(set(int(p) for p in pos)); ct = coord_table(coords, ci_of, upos, K); row = {p: i for i, p in enumerate(upos)}
    T = np.array([ct[p].ravel() for p in upos])
    return T[[row[int(p)] for p in pos]]
