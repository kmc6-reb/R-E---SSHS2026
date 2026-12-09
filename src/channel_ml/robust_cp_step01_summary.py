"""KCNH2 좌표 단독 대 PL 단독: rho0 0.1 간격 보충 실행(2026-12-05)을 기존 결과와 합치고 보고서용 표 값을 계산한다.

입력: results/gnm_robustness_cp_fixed_rhocal_acc08/KCNH2_merged_0.2to6.5_draws.csv (기존 17개 rho0)
      results/gnm_robustness_cp_fixed_rhocal_acc{01,03,07,09,11,12,13,14}/KCNH2_draws.csv (보충 8개)
출력: results/gnm_robustness_cp_fixed_rhocal_step01/KCNH2_merged_0.1to6.5_draws.csv, summary_thermal.csv
부트스트랩은 robust_fig_cp_diff.py와 같다(구조 표본 단위 복원추출, rng 시드 0, 10,000회, 백분위 95%).
사용법: python src/channel_ml/robust_cp_step01_summary.py [--check]  (--check: 기존 7개 rho0의 합산 값 재현만 확인)
"""
import sys, pathlib
import numpy as np, pandas as pd
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[2]; R = ROOT / "results"
B = 10000


def ci(G, rng):
    """G: (rep, k) 짝지은 차이. 열 평균의 부트스트랩 CI와 행 평균(합산)의 CI."""
    N = G.shape[0]
    boot = np.array([G[rng.integers(0, N, N)].mean(0) for _ in range(B)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return G.mean(0), lo, hi


def pooled(G, rng):
    N = G.shape[0]; p = G.mean(1)
    pb = np.array([p[rng.integers(0, N, N)].mean() for _ in range(B)])
    return p.mean(), *np.percentile(pb, [2.5, 97.5])


def piv(d, rhos):
    return {m: d[d.model == m].pivot(index="rep", columns="rho0", values="auc")[rhos] for m in ("좌표", "PL")}


old = pd.read_csv(R / "gnm_robustness_cp_fixed_rhocal_acc08" / "KCNH2_merged_0.2to6.5_draws.csv")
clean = {m: old[old.model == m].auc_clean.iloc[0] for m in ("좌표", "PL")}
if "--check" in sys.argv:
    rh = [0.2, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5]; P = piv(old, rh)
    print("기존 열적 범위 합산(보고서 +0.0124 [+0.0040, +0.0209]):", pooled((P["PL"] - P["좌표"]).values, np.random.default_rng(0)))
    sys.exit()
new = [pd.read_csv(R / f"gnm_robustness_cp_fixed_rhocal_acc{t}" / "KCNH2_draws.csv") for t in ("01", "03", "07", "09", "11", "12", "13", "14")]
for n_ in new:
    assert abs(n_[n_.model == "PL"].auc_clean.iloc[0] - clean["PL"]) < 1e-9 and n_.rep.nunique() == 20
d = pd.concat([old] + new, ignore_index=True); d["rho0"] = d.rho0.round(2)
OUT = R / "gnm_robustness_cp_fixed_rhocal_step01"; OUT.mkdir(exist_ok=True)
d.to_csv(OUT / "KCNH2_merged_0.1to6.5_draws.csv", index=False, encoding="utf-8-sig")

th = [round(0.1 * k, 1) for k in range(1, 16)]; P = piv(d, th)
mean, lo, hi = ci((P["PL"] - P["좌표"]).values, np.random.default_rng(0))
rows = []
print(f"clean 좌표 {clean['좌표']:.4f} PL {clean['PL']:.4f}")
for i, r in enumerate(th):
    c, p = P["좌표"][r].mean(), P["PL"][r].mean()
    rows.append(dict(rho0=r, coord_auc=c, pl_auc=p, coord_drop=c - clean["좌표"], pl_drop=p - clean["PL"], diff=mean[i], lo=lo[i], hi=hi[i]))
    print(f"{r:.1f}  좌표 {c:.3f}  PL {p:.3f}  하락 {c - clean['좌표']:+.3f} {p - clean['PL']:+.3f}  차이 {mean[i]:+.3f} [{lo[i]:+.3f}, {hi[i]:+.3f}]{'  *' if lo[i] > 0 or hi[i] < 0 else ''}")
pd.DataFrame(rows).to_csv(OUT / "summary_thermal.csv", index=False, encoding="utf-8-sig")
for name, rr in (("열적 범위 0.2-1.5 (0.1 간격 14개)", th[1:]), ("0.1-1.5 (15개)", th), ("0.1-6.5 전체", sorted(d.rho0.unique()))):
    Pp = piv(d, rr); G = (Pp["PL"] - Pp["좌표"]).values
    m, l, h = pooled(G, np.random.default_rng(0)); off = clean["PL"] - clean["좌표"]
    print(f"합산 {name}: 차이 {m:+.4f} [{l:+.4f}, {h:+.4f}]  하락폭 차이 {m - off:+.4f} [{l - off:+.4f}, {h - off:+.4f}]")
