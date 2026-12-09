"""GNM 섭동에 대한 persistence landscape(PL)의 변화량과 이론 상한(docs/gnm/)을 비교한다. ML 성능은 보지 않는다.

질문: "같은 잔기들이 GNM(또는 iid) 잡음으로 흔들릴 때 가중 alpha PL이 얼마나 변하는가?"
 - 국소 점구름은 원본 구조에서 반경 18 Å 이웃의 잔기 인덱스로 한 번 고르고, 섭동 후에도 재선택하지 않는다(경계 출입은 측정하지 않음).
 - 가중치 w_i = (잔기 반지름 Å)^2 (Zamyatnin 부피 -> 구 반지름, 약 5.9~14.4 Å^2). 변이 위치는 치환 아미노산의 반지름.
   필트레이션은 GUDHI weighted alpha(power distance)에 부호 있는 제곱근 q(a) = sign(a) sqrt|a| 를 적용한 값(Å).
 - H0는 무한 바 1개를 제거(reduced), H1·H2에 무한 바가 있으면 오류(compute_persistence(check_infinite=True)).
 - 주 실험: 스케일 s를 샘플링 전에 고정한 가우시안 섭동(GNM: s = rho0 sqrt(N/(3 trC)), iid: s = rho0/sqrt(3)), 기대 제곱 RMSD = rho0^2.
   보조(--exact_aux): 같은 가우시안 표본을 표본마다 RMSD가 정확히 rho0가 되도록 재조정한 변형(확률 모형이 다름, 증명의 상한은 그대로 적용되지 않음).
 - 기록(위치 x rho0 x 종류 x 반복마다): 실제 RMSD, 국소 최대 변위 R, 중심화 최대 변위 R_c, 격자 위 PL 최대 차이(grid_max_error, λ1~λ3·H0/H1/H2),
   결정론적 상한 eta(R), eta(R_c), 확률 상한 eta(B_delta), eta(B_delta,c) (delta = 0.05), c_*, c~_*.
   grid_max_error는 격자·층 위의 최대값이므로 연속 t 전체의 sup과 같다고 단정하지 않는다.
사용법: python src/channel_ml/gnm_pl_stability.py --datasets Kir2.1 KCNH2 [--n_pos 30] [--reps 8] [--exact_aux] [--selftest]
출력: results/gnm_stability/{데이터}_draws.csv, {데이터}_summary.csv, {데이터}_log.txt
"""
import argparse
import csv
import pathlib
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # 'Å' 등이 cp949 콘솔에서 오류를 내지 않게
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from channel_ml import data as D  # noqa: E402
from channel_ml.pl import landscape_layers  # noqa: E402
from tda.gnm import (GNMModel, displacement_rmsd, eta, gaussian_norm_factor, sample_iid_fixed_scale)  # noqa: E402
from tda.persistence import compute_persistence  # noqa: E402
from tda.residue_properties import residue_radius  # noqa: E402

OUT = D.ROOT / "results" / "gnm_stability"
RADIUS = 18.0
DELTA = 0.05
RHOS = (0.1, 0.3, 0.5, 1.0)
GRID = np.arange(-8.0, 14.0 + 1e-9, 0.05)
LAYERS = 3
AAS = "ACDEFGHIKLMNPQRSTVWY"


class Structure:
    """분석에 필요한 것: 전체 노드 좌표·아미노산, 변이 위치 -> 노드 인덱스, GNM(전체 노드에서 한 번 고유분해)."""

    def __init__(self, name):
        if name == "Kir2.1":
            S = D._kir_structure()
            self.coords, self.aa, self.center_index = S["xyz"], S["aa"], S["idx"]
            self.gnm = GNMModel(self.coords, cutoff=7.5)
        else:
            sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
            import robustness_gnm as rg  # 조립체 구성(BIOMT 4량체 등)과 GNM 준비를 재사용
            ga = rg.GeneAssembly(name, rg.GENE_CONFIG[name])
            self.coords, self.aa, self.center_index, self.gnm = ga.coords, ga.aa1s, ga.center_index, ga.gnm


def local_cloud(S, pos, rng):
    """원본에서 위치 pos 중심 18 Å 이웃의 노드 인덱스(고정)와 가중치(치환 아미노산의 반지름^2)."""
    ci = S.center_index[pos]
    sel = np.where(np.linalg.norm(S.coords - S.coords[ci], axis=1) <= RADIUS)[0]
    mut = rng.choice([a for a in AAS if a != S.aa[ci]])
    w = np.array([residue_radius(mut if j == ci else S.aa[j]) ** 2 for j in sel])
    return sel, w, mut


def pl_stack(points, w):
    dg = compute_persistence(points, max_dim=2, weights=w, check_infinite=True)
    return np.stack([landscape_layers(dg[d], GRID, LAYERS) for d in range(3)])  # (3, LAYERS, T)


def selftest(S, log):
    """샘플링 모형 점검: E[RMSD^2] = rho0^2, Var 공식 (5)(6), 공분산 복원."""
    g = S.gnm; rho0 = 1.0; M = 400
    r2 = np.array([displacement_rmsd(g.sample_fixed_scale(rho0, seed=i)) ** 2 for i in range(M)])
    pred_cv2 = 2.0 / (3.0 * g.r_eff)
    log(f"[selftest] N={g.n_nodes}, 사용 모드 {len(g.eigenvalues)}, 0-모드 {g.n_zero}, trC={g.trC:.2f}, r_eff={g.r_eff:.1f}")
    log(f"[selftest] E[RMSD^2] 표본평균 {r2.mean():.4f} (목표 {rho0 ** 2:.4f}); CV^2 표본 {r2.var(ddof=1) / r2.mean() ** 2:.4f} vs 예측 2/(3 r_eff)={pred_cv2:.4f}")
    iid = np.array([displacement_rmsd(sample_iid_fixed_scale(g.n_nodes, rho0, seed=i)) ** 2 for i in range(M)])
    log(f"[selftest] iid E[RMSD^2] {iid.mean():.4f}; CV^2 {iid.var(ddof=1) / iid.mean() ** 2:.5f} vs 2/(3N)={2 / (3 * g.n_nodes):.5f}")
    idx = np.arange(0, g.n_nodes, max(1, g.n_nodes // 40))
    D_ = np.stack([g.sample_fixed_scale(rho0, seed=1000 + i)[idx] for i in range(M)])  # (M, n, 3)
    s2 = g.scale_for_rmsd(rho0) ** 2
    emp = np.einsum("mia,mja->ij", D_, D_) / (3 * M)
    ref = s2 * g.local_cov(idx)
    log(f"[selftest] 공분산 복원 상대 오차(Frobenius, M={M}): {np.linalg.norm(emp - ref) / np.linalg.norm(ref):.3f}")


def run(name, n_pos, reps, exact_aux, do_selftest):
    OUT.mkdir(parents=True, exist_ok=True); lines = []

    def log(s=""):
        print(s, flush=True); lines.append(s)
    S = Structure(name); g = S.gnm; N = g.n_nodes
    log(f"# {name}: 노드 N={N}, 사용 모드 {len(g.eigenvalues)}, 0-모드 {g.n_zero}, trC={g.trC:.2f}, r_eff={g.r_eff:.1f}, "
        f"예측 CV(RMSD^2)={np.sqrt(2 / (3 * g.r_eff)):.3f} (GNM) vs {np.sqrt(2 / (3 * N)):.3f} (iid)")
    if do_selftest:
        selftest(S, log)
    d = D.load(name)
    pos = np.array(sorted(set(int(p) for p in d.pos) & set(S.center_index)))
    rng = np.random.default_rng(7)
    pos = np.sort(rng.choice(pos, size=min(n_pos, len(pos)), replace=False))
    clouds = {int(p): local_cloud(S, int(p), rng) for p in pos}
    base = {p: pl_stack(S.coords[sel], w) for p, (sel, w, _) in clouds.items()}
    cs = {p: g.local_c_stars(sel) for p, (sel, _, _) in clouds.items()}
    log(f"위치 {len(pos)}개, 국소 점 수 n = {min(len(c[0]) for c in clouds.values())}~{max(len(c[0]) for c in clouds.values())}, "
        f"r_* = {min(np.sqrt(c[1].max()) for c in clouds.values()):.2f}~{max(np.sqrt(c[1].max()) for c in clouds.values()):.2f} Å, "
        f"c_*(GNM) 평균 {np.mean([c[0] for c in cs.values()]):.3f}, c~_*(GNM) 평균 {np.mean([c[1] for c in cs.values()]):.3f}, 전체 평균 C_ii {g.C_diag.mean():.3f}")
    rows = []
    for ri, rho0 in enumerate(RHOS):
        for rep in range(reps):
            seed = 10_000 * ri + rep
            draws = {"GNM": g.sample_fixed_scale(rho0, seed=seed), "iid": sample_iid_fixed_scale(N, rho0, seed=seed)}
            s_of = {"GNM": g.scale_for_rmsd(rho0), "iid": rho0 / np.sqrt(3.0)}
            for kind, delta_full in draws.items():
                variants = [("fixed", delta_full)]
                if exact_aux:
                    variants.append(("exact", delta_full * (rho0 / displacement_rmsd(delta_full))))
                for mode, dl_full in variants:
                    rmsd = displacement_rmsd(dl_full)
                    for p, (sel, w, mut) in clouds.items():
                        dl = dl_full[sel]; n = len(sel); r_star = float(np.sqrt(w.max()))
                        R = float(np.linalg.norm(dl, axis=1).max()); Rc = float(np.linalg.norm(dl - dl.mean(0), axis=1).max())
                        pert = pl_stack(S.coords[sel] + dl, w)
                        err = np.abs(pert - base[p]).max(axis=(1, 2))  # H0, H1, H2
                        c_star, c_tilde = (cs[p] if kind == "GNM" else (1.0, 1.0 - 1.0 / n))
                        f = gaussian_norm_factor(n, DELTA)
                        B = s_of[kind] * np.sqrt(c_star) * f; Bc = s_of[kind] * np.sqrt(c_tilde) * f
                        rows.append(dict(dataset=name, mode=mode, kind=kind, rho0=rho0, rep=rep, pos=p, mut=mut, n_local=n, r_star=r_star,
                                         rmsd_all=rmsd, R=R, Rc=Rc, c_star=c_star, c_tilde=c_tilde,
                                         grid_max_error=float(err.max()), err_H0=float(err[0]), err_H1=float(err[1]), err_H2=float(err[2]),
                                         eta_R=eta(R, r_star), eta_Rc=eta(Rc, r_star), B=B, Bc=Bc, eta_B=eta(B, r_star), eta_Bc=eta(Bc, r_star)))
        log(f"  rho0={rho0} 완료")
    keys = list(rows[0])
    with open(OUT / f"{name}_draws.csv", "w", newline="", encoding="utf-8") as fh:
        w_ = csv.DictWriter(fh, fieldnames=keys); w_.writeheader(); w_.writerows(rows)
    summ = []
    log("\n=== 요약 (주 실험 mode=fixed; 평균) ===")
    log(f"{'종류':<5}{'rho0':>5} | {'RMSD(전체)':>10} | {'R':>5} {'R_c':>5} | {'grid_max_error':>14} | {'eta(R_c)':>8} {'eta(Bc)':>8} | 확률상한 포함률 R<=B  Rc<=Bc  err<=eta(Bc)")
    for mode in sorted({r['mode'] for r in rows}, reverse=True):
        for kind in ("GNM", "iid"):
            for rho0 in RHOS:
                rs = [r for r in rows if r["mode"] == mode and r["kind"] == kind and r["rho0"] == rho0]
                a = lambda k: float(np.mean([r[k] for r in rs]))
                covR = float(np.mean([r["R"] <= r["B"] for r in rs])); covRc = float(np.mean([r["Rc"] <= r["Bc"] for r in rs]))
                covE = float(np.mean([r["grid_max_error"] <= r["eta_Bc"] for r in rs]))
                ok = all(r["grid_max_error"] <= r["eta_Rc"] + 1e-9 and r["grid_max_error"] <= r["eta_R"] + 1e-9 for r in rs)
                summ.append([mode, kind, rho0, a("rmsd_all"), a("R"), a("Rc"), a("grid_max_error"), a("eta_R"), a("eta_Rc"), a("eta_Bc"), covR, covRc, covE, ok])
                log(f"{mode[:5]:<6}{kind:<4}{rho0:>5} | {a('rmsd_all'):>10.3f} | {a('R'):>5.2f} {a('Rc'):>5.2f} | {a('grid_max_error'):>14.3f} | {a('eta_Rc'):>8.2f} {a('eta_Bc'):>8.2f} |"
                    f" {covR:>6.2f} {covRc:>6.2f} {covE:>6.2f}  결정론적 상한 위반 없음={ok}")
    with open(OUT / f"{name}_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w_ = csv.writer(fh)
        w_.writerow(["mode", "kind", "rho0", "rmsd_all", "R", "Rc", "grid_max_error", "eta_R", "eta_Rc", "eta_Bc", "cover_R_le_B", "cover_Rc_le_Bc", "cover_err_le_eta_Bc", "no_violation_deterministic"])
        w_.writerows(summ)
    (OUT / f"{name}_log.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["Kir2.1", "KCNH2"]); ap.add_argument("--n_pos", type=int, default=30)
    ap.add_argument("--reps", type=int, default=8); ap.add_argument("--exact_aux", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    for nm in a.datasets:
        run(nm, a.n_pos, a.reps, a.exact_aux, a.selftest)
