"""ρ0(조립체 전체 RMSD 눈금)가 변이 주변 국소 영역에서 실제로 얼마의 변형인지, 실험 B-factor는 어느 크기인지 단백질별로 계산한다.

(1) 국소 RMSD: 변이 위치마다 원본 구조에서 중심 Cα로부터 반경 18 Å 안의 Cα 집합을 잡고, 섭동 구조에서 같은 원자들의 좌표와 비교한다.
    - aligned: 평행이동·회전을 최적(Kabsch)으로 제거한 뒤의 RMSD (이웃의 상대 배치가 얼마나 바뀌었나; PL·좌표 특징이 보는 양)
    - unaligned: 정렬 없이 계산한 이웃 원자 변위의 제곱평균제곱근
    섭동은 gnm_robustness_vc.py와 같은 시드(1000*rho 인덱스 + rep)와 방식(GNM 고정 스케일, iid)이다.
(2) B-factor: 기준 사슬 Cα의 실험 B로부터 RMSF = sqrt(3B/(8π²)), GNM 예측 C_ii와의 상관, 최소제곱으로 맞춘 스케일 s²에서 나온 등가 ρ0.
    GNM의 E|Δr_i|² = 3 s² C_ii 이므로 B_i = 8π² s² C_ii. 등가 ρ0 = s·sqrt(3 tr C / N).
출력: results/gnm_local_rmsd/{데이터}_local_rmsd.csv, {데이터}_bfactor.txt
사용법: python src/channel_ml/gnm_local_rmsd.py KCNH2 [--reps 5]
"""
import argparse
import csv
import pathlib
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SRC = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC)); sys.path.insert(0, str(SRC / "experiments"))

RADIUS = 18.0
STRUCT_FILE = {"KCNH2": ("5VA2.pdb", "A"), "RYR2": ("7U9R.cif", "A"), "Kir2.1": ("dms/7ZDZ.pdb", "A")}


def kabsch_rmsd(P, Q):
    """P, Q: (n,3). 평행이동·회전을 제거한 RMSD."""
    P = P - P.mean(0); Q = Q - Q.mean(0)
    H = P.T @ Q
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    S2 = S.copy(); S2[-1] *= d
    e = (P ** 2).sum() + (Q ** 2).sum() - 2 * S2.sum()
    return float(np.sqrt(max(e, 0.0) / len(P)))


def read_bfactors(rawpath, chain_id):
    from tda.assembly import _get_structure
    from tda.residue_properties import THREE_TO_ONE
    st = _get_structure(rawpath)
    ch = None
    for model in st:
        if chain_id in [c.id for c in model]:
            ch = model[chain_id]; break
        break
    out = {}
    for res in ch:
        if res.id[0] == " " and res.resname in THREE_TO_ONE and "CA" in res:
            out[int(res.id[1])] = float(res["CA"].get_bfactor())
    return out


def run(name, reps):
    from channel_ml import data as D
    from channel_ml.coord_feat import load_structure
    from tda.gnm import GNMModel, displacement_rmsd, sample_iid_fixed_scale
    import robustness_gnm as rg

    OUT = D.ROOT / "results" / "gnm_local_rmsd"; OUT.mkdir(parents=True, exist_ok=True)
    d = D.load(name)
    coords, aa, ci_of, copy, res = load_structure(name); N = len(coords)
    if name == "Kir2.1":
        g = GNMModel(coords, cutoff=7.5)
    else:
        ga = rg.GeneAssembly(name, rg.GENE_CONFIG[name]); g = ga.gnm
        assert np.allclose(ga.coords, coords)
    upos = sorted(set(int(p) for p in d.pos))
    sel = {p: np.where(np.linalg.norm(coords - coords[ci_of[p]], axis=1) <= RADIUS)[0] for p in upos}
    nloc = np.array([len(v) for v in sel.values()])
    print(f"[{name}] N={N}, 변이 위치 {len(upos)}개, 국소 이웃 수 중앙값 {int(np.median(nloc))} (범위 {nloc.min()}–{nloc.max()}), tr C={g.trC:.2f}", flush=True)

    rows = []
    for ri, rho0 in enumerate([0.5, 1.0, 1.5]):
        for kind in ("GNM", "iid"):
            ga_, gu_, gl_ = [], [], []
            for rep in range(reps):
                seed = 1000 * ri + rep
                delta = g.sample_fixed_scale(rho0, seed=seed) if kind == "GNM" else sample_iid_fixed_scale(N, rho0, seed=seed)
                cp = coords + delta
                al = [kabsch_rmsd(coords[sel[p]], cp[sel[p]]) for p in upos]
                un = [float(np.sqrt((delta[sel[p]] ** 2).sum(1).mean())) for p in upos]
                rows.append(dict(kind=kind, rho0=rho0, rep=rep, global_rmsd=displacement_rmsd(delta), local_aligned_mean=float(np.mean(al)),
                                 local_aligned_rms=float(np.sqrt(np.mean(np.square(al)))), local_unaligned_rms=float(np.sqrt(np.mean(np.square(un))))))
                ga_.append(rows[-1]["global_rmsd"]); gu_.append(rows[-1]["local_unaligned_rms"]); gl_.append(rows[-1]["local_aligned_rms"])
            print(f"  rho0={rho0} {kind:<3} | 전체 RMSD {np.sqrt(np.mean(np.square(ga_))):.3f} | 국소(정렬 없이) {np.sqrt(np.mean(np.square(gu_))):.3f} | 국소(정렬 후) {np.sqrt(np.mean(np.square(gl_))):.3f}", flush=True)
    with open(OUT / f"{name}_local_rmsd.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # B-factor
    fname, chain = STRUCT_FILE[name]
    raw = D.ROOT / "data" / "raw" / fname
    bf = read_bfactors(raw, chain)
    ids = [p for p in sorted(bf) if p in ci_of]
    B = np.array([bf[p] for p in ids]); Cd = np.array([g.C_diag[ci_of[p]] for p in ids])
    from scipy.stats import pearsonr, spearmanr
    s2 = float((B * Cd).sum() / (8 * np.pi ** 2 * (Cd ** 2).sum()))
    s2_ratio = float(B.mean() / (8 * np.pi ** 2 * Cd.mean()))
    rho_b = float(np.sqrt(s2) * np.sqrt(3 * g.trC / N)); rho_b2 = float(np.sqrt(s2_ratio) * np.sqrt(3 * g.trC / N))
    rmsf = float(np.sqrt(3 * B.mean() / (8 * np.pi ** 2)))
    lines = [f"[{name}] 구조 {fname} 사슬 {chain}: Cα {len(ids)}개 (B 평균 {B.mean():.1f}, 중앙값 {np.median(B):.1f}, 범위 {B.min():.1f}–{B.max():.1f}, 표준편차 {B.std():.1f})",
             f"  실험 B에서 RMSF = sqrt(3 B/(8π²)) = {rmsf:.2f} Å (평균 B 기준)",
             f"  GNM C_ii와의 상관: Pearson {pearsonr(B, Cd)[0]:+.2f}, Spearman {spearmanr(B, Cd)[0]:+.2f}",
             f"  B ≈ 8π² s² C_ii 최소제곱 → 등가 ρ0 = {rho_b:.2f} Å (평균비 기준 {rho_b2:.2f} Å)"]
    print("\n".join(lines), flush=True)
    (OUT / f"{name}_bfactor.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args(); run(a.name, a.reps)
