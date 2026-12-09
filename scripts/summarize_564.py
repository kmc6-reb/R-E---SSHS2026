"""5.6.4절(좌표 단독 대 PL 단독, KCNH2)의 rho0별 실행 결과를 합쳐 보고서 수치를 계산한다.

입력: results/gnm_robustness_cp_fixed*/KCNH2_draws.csv (scripts/run_564.sh가 만든 폴더 전부)
출력: results/robust_564/KCNH2_merged_draws.csv, summary_thermal.csv, 화면 출력(합산 차이)
부트스트랩: 구조 표본 단위 복원추출, rng 시드 0, 10,000회, 백분위 95% (src/channel_ml/robust_cp_step01_summary.py와 같다).

사용법: python scripts/summarize_564.py [--root <프로젝트 루트>]
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
B = 10000
COORD, PL = "좌표", "PL"


def ci(G, rng):
    N = G.shape[0]
    boot = np.array([G[rng.integers(0, N, N)].mean(0) for _ in range(B)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return G.mean(0), lo, hi


def pooled(G, rng):
    N = G.shape[0]; p = G.mean(1)
    pb = np.array([p[rng.integers(0, N, N)].mean() for _ in range(B)])
    return p.mean(), *np.percentile(pb, [2.5, 97.5])


def piv(d, rhos):
    return {m: d[d.model == m].pivot(index="rep", columns="rho0", values="auc")[rhos] for m in (COORD, PL)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parents[1]))
    ap.add_argument("--merged", help="이미 합친 draws csv를 바로 쓸 때(검증용)")
    a = ap.parse_args(); R = pathlib.Path(a.root) / "results"
    files = [pathlib.Path(a.merged)] if a.merged else sorted(R.glob("gnm_robustness_cp_fixed*/KCNH2_draws.csv"))
    assert files, "results/gnm_robustness_cp_fixed*/KCNH2_draws.csv 가 없습니다. scripts/run_564.sh를 먼저 실행하세요."
    d = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
    d = d[d.kind == "GNM"].copy(); d["rho0"] = d.rho0.round(2)
    assert not d.duplicated(["rho0", "rep", "model"]).any(), "같은 (rho0, rep, model)이 두 번 있습니다"
    assert d.groupby("rho0").rep.nunique().eq(20).all(), d.groupby("rho0").rep.nunique()
    clean = {m: d[d.model == m].auc_clean.iloc[0] for m in (COORD, PL)}
    for m in (COORD, PL):
        assert np.allclose(d[d.model == m].auc_clean, clean[m], atol=1e-3)
    OUT = R / "robust_564"; OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / "KCNH2_merged_draws.csv", index=False, encoding="utf-8-sig")

    rhos = sorted(d.rho0.unique())
    print(f"입력 폴더 {len(files)}개, rho0 {len(rhos)}개: {rhos}")
    print(f"섭동 없음: 좌표 {clean[COORD]:.4f}, PL {clean[PL]:.4f}")
    th = [r for r in rhos if r <= 1.5]; P = piv(d, th)
    mean, lo, hi = ci((P[PL] - P[COORD]).values, np.random.default_rng(0))
    rows = []
    for i, r in enumerate(th):
        c, p = P[COORD][r].mean(), P[PL][r].mean()
        rows.append(dict(rho0=r, coord_auc=c, pl_auc=p, coord_drop=c - clean[COORD], pl_drop=p - clean[PL], diff=mean[i], lo=lo[i], hi=hi[i]))
        print(f"{r:.1f}  좌표 {c:.3f}  PL {p:.3f}  하락 {c - clean[COORD]:+.3f} {p - clean[PL]:+.3f}  "
              f"차이 {mean[i]:+.3f} [{lo[i]:+.3f}, {hi[i]:+.3f}]{'  *' if lo[i] > 0 or hi[i] < 0 else ''}")
    pd.DataFrame(rows).to_csv(OUT / "summary_thermal.csv", index=False, encoding="utf-8-sig")
    print(f"차이 > 0인 rho0: {sum(x['diff'] > 0 for x in rows)}/{len(rows)}, 신뢰구간이 0을 제외: {sum(x['lo'] > 0 for x in rows)}/{len(rows)}")
    off = clean[PL] - clean[COORD]
    for name, rr in (("주 결과: 열적 범위 0.2-1.5 (14개)", [r for r in th if r >= 0.2]),
                     ("0.2 이상 전체(스트레스 시험 포함)", [r for r in rhos if r >= 0.2])):
        Pp = piv(d, rr); m, l, h = pooled((Pp[PL] - Pp[COORD]).values, np.random.default_rng(0))
        print(f"{name}: AUC 차이 {m:+.4f} [{l:+.4f}, {h:+.4f}], 하락폭 차이 {m - off:+.4f} [{l - off:+.4f}, {h - off:+.4f}]")


if __name__ == "__main__":
    main()
