"""Kir2.1 섭동 robustness: 구조 표본 5개(gnm_robustness_vc_fixed) + 추가 표본(gnm_robustness_vc_fixed_more)을 합쳐 중앙값으로 비교한다.
vanilla + 좌표 vs vanilla + PL, 고정 XGB 설정, GNM, 이웃 재선택. 쌍(같은 구조 표본) 차이의 중앙값과 부트스트랩 95% 구간, 부호 일치 비율도 낸다."""
import csv, pathlib, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = pathlib.Path(__file__).resolve().parents[2]
name = sys.argv[1] if len(sys.argv) > 1 else "Kir2.1"
rows = []
for d in ("gnm_robustness_vc_fixed", "gnm_robustness_vc_fixed_more"):
    f = ROOT / "results" / d / f"{name}_draws.csv"
    if f.exists():
        rows += list(csv.DictReader(open(f, encoding="utf-8-sig")))
M = ("vanilla + 좌표", "vanilla + PL")
rng = np.random.default_rng(0)
out = []
print(f"[{name}] 구조 표본 수 ρ0별: " + ", ".join(f"{rho}: {len({int(r['rep']) for r in rows if r['rho0'] == rho})}" for rho in sorted({r['rho0'] for r in rows}, key=float)))
print(f"{'rho0':>5} | " + " | ".join(f"{m} 중앙값(Δ)" for m in M) + " | 차이(PL−좌표) 중앙값 [95% 부트스트랩] | PL이 높은 표본")
for rho in sorted({r["rho0"] for r in rows}, key=float):
    a = {m: {int(r["rep"]): float(r["auc"]) for r in rows if r["rho0"] == rho and r["model"] == m} for m in M}
    reps = sorted(set(a[M[0]]) & set(a[M[1]]))
    c = {m: float([r for r in rows if r["model"] == m][0]["auc_clean"]) for m in M}
    med = {m: float(np.median([a[m][k] for k in reps])) for m in M}
    diff = np.array([a[M[1]][k] - a[M[0]][k] for k in reps])
    bs = [np.median(rng.choice(diff, len(diff))) for _ in range(5000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out.append((float(rho), len(reps), med, c, float(np.median(diff)), float(lo), float(hi), int((diff > 0).sum())))
    print(f"{rho:>5} | " + " | ".join(f"{med[m]:.4f} ({med[m] - c[m]:+.4f})" for m in M) + f" | {np.median(diff):+.4f} [{lo:+.4f}, {hi:+.4f}] | {(diff > 0).sum()}/{len(diff)}")
with open(ROOT / "results" / "gnm_robustness_vc_fixed_more" / f"{name}_median_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh); w.writerow(["rho0", "n_reps", "median_auc_좌표", "median_auc_PL", "clean_좌표", "clean_PL", "median_diff_PL_minus_좌표", "ci_lo", "ci_hi", "n_PL_higher"])
    for rho, n, med, c, d_, lo, hi, k in out:
        w.writerow([rho, n, med[M[0]], med[M[1]], c[M[0]], c[M[1]], d_, lo, hi, k])
