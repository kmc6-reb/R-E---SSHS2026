"""GNM 섭동 robustness: 좌표 단독 대 PL 단독 (vanilla 없음) (KCNH2, RYR2, Kir2.1). 이웃은 섭동 구조에서 재선택(reselect)만 사용한다.

gnm_robustness_ml.py와 같은 방식이다.
 - 학습은 항상 원본(섭동 없는) 구조의 특징으로만, 평가는 test 변이의 특징을 섭동 구조에서 다시 계산한다.
 - 분할·모델은 ml_seedloop_coords.py와 같다: 바깥 4-fold 위치 블록 분할(시드 0), fold·특징별로 저장된 TPE 설정(results/ml_seedloop_coords/{데이터}_best_params.json)을
   그대로 사용(재튜닝 없음), XGBoost random_state 0..N_RS-1은 평균. 섭동 없는 기준선은 ml_seedloop_coords 결과와 일치해야 한다.
 - 섭동: 조립체 전체 노드에서 한 번 뽑은 하나의 "섭동된 구조"를 모든 test 변이가 공유한다. rho0 = 0.5/1.0/1.5 Å(전체 노드 기준 기대 제곱 RMSD),
   종류 = GNM(고정 스케일, docs/gnm/) / iid(같은 rho0). 구조 표본(reps)마다 다른 섭동.
 - 이웃 재선택: 섭동 구조에서 반경 18 Å 이웃을 다시 고른다. vanilla의 이웃 수와 무게중심 거리, 좌표 특징(국소 좌표계·가까운 순 K개), PL의 점군이 모두 섭동 좌표에서 다시 계산된다.
   변이 위치의 치환 아미노산 반지름 가중치와 다른 잔기의 가중치는 섭동 전후에 같다.
출력: results/gnm_robustness_coords/{데이터}_draws.csv, _summary.csv, _log.txt
사용법: python src/channel_ml/gnm_robustness_coords2.py KCNH2 [--reps 5] [--n_rs 10] [--jobs 11] [--rhos 0.5 1.0 1.5] [--smoke] [--smoke_cfg]
  --fixed_hp: TPE 없이 모든 fold·모델에 같은 고정 XGB 설정과 PL 격자(DEFAULT_*)를 쓰고 results/gnm_robustness_vc_fixed에 쓴다.
  --smoke_cfg: TPE 설정 파일 없이 고정 설정으로 점검만 한다(결과는 쓰지 않는 용도).
"""
import argparse
import csv
import json
import pathlib
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SRC = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC)); sys.path.insert(0, str(SRC / "experiments"))
from channel_ml.gnm_robustness_ml import _init, _task  # noqa: E402

MODELS = ["좌표", "PL"]
DEFAULT_HP = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)
DEFAULT_GRID = dict(layers=3, step=0.5, h0=(-3.0, 2.0), h1=(-2.0, 5.0), h2=(-1.0, 5.0))


def run(name, reps, n_rs, jobs, rhos, smoke_cfg, tag_smoke, rep_start=0, tag=""):
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    from xgboost import XGBClassifier
    from channel_ml import data as D
    from channel_ml.coord_feat import K_DEFAULT, coord_matrix, load_structure
    from channel_ml.ml_tpe import block_folds
    from channel_ml.pl import Bank
    from tda.gnm import GNMModel, displacement_rmsd, sample_iid_fixed_scale

    OUT = D.ROOT / "results" / ("gnm_robustness_cp_smoke" if tag_smoke else ("gnm_robustness_cp_fixed" if smoke_cfg else "gnm_robustness_cp")); OUT = OUT.parent / (OUT.name + "_rhocal") if list(rhos) != [0.5, 1.0, 1.5] and not tag_smoke else OUT
    OUT = OUT.parent / (OUT.name + tag) if tag else OUT
    OUT.mkdir(parents=True, exist_ok=True); lines = []

    def log(s=""):
        print(s, flush=True); lines.append(s)
    d = D.load(name); y, n = d.y, len(d.y)
    coords, aa, ci_of, _, _ = load_structure(name); N = len(coords)
    if name == "Kir2.1":
        g = GNMModel(coords, cutoff=7.5)
        z = np.load(D.PROC / "dms_eda" / "kir21_ml_diagrams.npz", allow_pickle=True)
        mut = np.array([k.split("_")[1] for k in z["key"][z["ok"]]])
    else:
        import robustness_gnm as rg
        ga = rg.GeneAssembly(name, rg.GENE_CONFIG[name]); g = ga.gnm
        assert np.allclose(ga.coords, coords)
        h = np.load(D.PROC / "honest_features_r18.npz", allow_pickle=True); zz = np.load(D.PROC / "ion_eda" / "diagrams.npz", allow_pickle=True)
        mut = h["mut"][np.where((h["gene"] == name) & zz["ok"])[0]]
    items = [(int(p), str(m)) for p, m in zip(d.pos, mut)]
    K = K_DEFAULT
    log(f"# {name}: n={n} (라벨1 {int(y.sum())}), 노드 N={N}, 사용 모드 {len(g.eigenvalues)}, r_eff={g.r_eff:.1f}; 위치 {len(set(d.pos))}개; K={K}; reps={reps}, rho0={rhos}, "
        f"XGB random_state 0..{n_rs - 1}, 이웃 reselect만, 작업 프로세스 {jobs}")

    ex = ProcessPoolExecutor(max_workers=jobs, initializer=_init, initargs=(aa, ci_of, {}))
    chunk = max(20, n // (jobs * 4)); parts = [items[s:s + chunk] for s in range(0, n, chunk)]

    def perturbed_diagrams(c):
        res = []
        for r in ex.map(_task, [(c, "reselect", p) for p in parts]):
            res += r
        obj = lambda k: D.obj_array([r[k] for r in res])  # noqa: E731
        return (obj(0), obj(1), obj(2)), np.array([r[3] for r in res])

    t0 = time.time(); k_chk = 120
    dg_chk, nn_chk = perturbed_diagrams(coords)
    diff = max(float(np.abs(a - b).max()) if a.shape == b.shape else 9e9 for dim in range(3) for a, b in zip(dg_chk[dim][:k_chk], d.diagrams[dim][:k_chk]))
    cen_idx = np.array([ci_of[p] for p, _ in items]); cd = np.linalg.norm(coords[cen_idx] - coords.mean(0), axis=1)
    log(f"[정합성] 저장 다이어그램 대비 최대 차이(처음 {k_chk}개) {diff:.2e}; 무게중심 거리 최대 차이 {np.abs(cd - d.vanilla[:, 0]).max():.2e}; 이웃 수 불일치 {int((nn_chk != d.vanilla[:, 1]).sum())}개 ({time.time() - t0:.0f}s)")
    assert diff < 1e-6 and np.abs(cd - d.vanilla[:, 0]).max() < 1e-3 and (nn_chk == d.vanilla[:, 1]).all()  # 저장된 vanilla는 float32 정밀도(차이 ~1e-5 Å)

    folds = block_folds(d.groups, y, np.arange(n), 4, 0)
    cfg = {}
    if smoke_cfg:
        for f in range(4):
            for m in MODELS:
                cfg[(f, m)] = (None if m == "좌표" else DEFAULT_GRID, DEFAULT_HP)
    else:
        raise SystemExit("gnm_robustness_cp.py는 --fixed_hp(또는 --smoke_cfg)만 지원한다")
        for src, mm, nm in (("ml_seedloop_coords", "baseline", "vanilla + 좌표"), ("ml_seedloop", "vanilla + PL", "vanilla + PL")):
            pj = json.load(open(D.ROOT / "results" / src / f"{name}_best_params.json", encoding="utf-8"))
            for r in pj:
                if r["model"] != mm:
                    continue
                gr = r["grid"]
                if gr is not None:
                    gr = dict(layers=gr["layers"], step=gr["step"], **{k_: (tuple(gr[k_]) if gr[k_] is not None else None) for k_ in ("h0", "h1", "h2")})
                cfg[(r["fold"], nm)] = (gr, r["xgb"])

    def feats(m, gr, bank, base, van):
        return base[:, van.shape[1]:] if m == "좌표" else bank.mat(gr)
    bank0 = Bank(d.diagrams); base0 = np.c_[d.vanilla, coord_matrix(d.pos, coords, ci_of, K)]
    models = {}
    for f, (tr, te) in enumerate(folds):
        pw = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
        for m in MODELS:
            gr, hp = cfg[(f, m)]; X = feats(m, gr, bank0, base0, d.vanilla)
            for rs in range(n_rs):
                models[(f, m, rs)] = XGBClassifier(scale_pos_weight=pw, n_jobs=jobs, random_state=rs, verbosity=0, **hp).fit(X[tr], y[tr])

    def evaluate(bank, base, van):
        res = {}
        for m in MODELS:
            Xte = {f: feats(m, cfg[(f, m)][0], bank, base, van)[te] for f, (tr, te) in enumerate(folds)}
            aucs = []; baccs = []; accs = []
            for rs in range(n_rs):
                oof = np.zeros(n)
                for f, (tr, te) in enumerate(folds):
                    oof[te] = models[(f, m, rs)].predict_proba(Xte[f])[:, 1]
                aucs.append(roc_auc_score(y, oof))
                pred = (oof >= 0.5).astype(int)
                baccs.append(balanced_accuracy_score(y, pred)); accs.append(float((pred == y).mean()))
            res[m] = float(np.mean(aucs)); res[(m, "bacc")] = float(np.mean(baccs)); res[(m, "acc")] = float(np.mean(accs))
        return res
    clean = evaluate(bank0, base0, d.vanilla)
    log("[기준선(섭동 없음)] pooled AUC (random_state 평균): " + ", ".join(f"{m} {clean[m]:.4f}" for m in MODELS) + " | bacc " + ", ".join(f"{m} {clean[(m, 'bacc')]:.4f}" for m in MODELS) + " | acc " + ", ".join(f"{m} {clean[(m, 'acc')]:.4f}" for m in MODELS))
    if not smoke_cfg:
        try:
            sl = {r["model"]: float(r["auc_mean_or_diff"]) for r in csv.DictReader(open(D.ROOT / "results" / "ml_seedloop_coords" / f"{name}.csv", encoding="utf-8-sig")) if r["model"] in MODELS}
            log("[ml_seedloop_coords 결과(random_state 0..9 평균)] " + ", ".join(f"{m} {sl[m]:.4f}" for m in MODELS))
        except Exception:  # noqa: BLE001
            pass

    rows = []
    for ri, rho0 in enumerate(rhos):
        for rep in range(rep_start, reps):
            seed = 1000 * ri + rep
            for kind in ("GNM",):
                delta = g.sample_fixed_scale(rho0, seed=seed) if kind == "GNM" else sample_iid_fixed_scale(N, rho0, seed=seed)
                cp = coords + delta; rmsd = displacement_rmsd(delta); cpen = cp.mean(0)
                dg, nn = perturbed_diagrams(cp)
                van = d.vanilla.copy(); van[:, 0] = np.linalg.norm(cp[cen_idx] - cpen, axis=1); van[:, 1] = nn
                base = np.c_[van, coord_matrix(d.pos, cp, ci_of, K)]
                res = evaluate(Bank(dg), base, van)
                for m in MODELS:
                    rows.append(dict(kind=kind, rho0=rho0, rep=rep, model=m, rmsd_all=rmsd, auc=res[m], auc_clean=clean[m], delta_auc=res[m] - clean[m], bacc=res[(m, 'bacc')], bacc_clean=clean[(m, 'bacc')], acc=res[(m, 'acc')], acc_clean=clean[(m, 'acc')]))
                log(f"  rho0={rho0} rep={rep} {kind:<3} RMSD={rmsd:.3f} | " + "  ".join(f"{m} {res[m]:.4f}" for m in MODELS) + f" | 차이 {res[MODELS[1]] - res[MODELS[0]]:+.4f}  [{time.time() - t0:.0f}s]" + " | bacc " + " ".join(f"{m}={res[(m, 'bacc')]:.4f}" for m in MODELS) + " acc " + " ".join(f"{m}={res[(m, 'acc')]:.4f}" for m in MODELS))
        with open(OUT / f"{name}_draws.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w_ = csv.DictWriter(fh, fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)

    log("\n=== 요약: pooled AUC 평균 ± SD (구조 표본 reps개) (ΔAUC = 섭동 AUC − 기준선) ===")
    summ = [["kind", "rho0", "model", "auc_mean", "auc_sd", "delta_auc_mean", "delta_auc_sd", "clean_auc", "n_reps"]]
    log(f"{'rho0':>5} {'종류':<4} | " + " | ".join(f"{m:<26}" for m in MODELS) + " | PL − 좌표")
    for rho0 in rhos:
        for kind in ("GNM",):
            cells = []; auc_by = {}
            for m in MODELS:
                a = np.array([r["auc"] for r in rows if (r["kind"], r["rho0"], r["model"]) == (kind, rho0, m)]); auc_by[m] = a
                dA = a - clean[m]; summ.append([kind, rho0, m, a.mean(), a.std(), dA.mean(), dA.std(), clean[m], len(a)])
                cells.append(f"{a.mean():.4f}±{a.std():.4f} ({dA.mean():+.4f})")
            dd = auc_by[MODELS[1]] - auc_by[MODELS[0]]
            log(f"{rho0:>5} {kind:<4} | " + " | ".join(f"{c:<26}" for c in cells) + f" | {dd.mean():+.4f} ± {dd.std():.4f}")
    log(f"\n기준선(섭동 없음)의 PL − 좌표: {clean[MODELS[1]] - clean[MODELS[0]]:+.4f}")
    with open(OUT / f"{name}_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerows(summ)
    (OUT / f"{name}_log.txt").write_text("\n".join(lines), encoding="utf-8")
    ex.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--n_rs", type=int, default=10); ap.add_argument("--jobs", type=int, default=11)
    ap.add_argument("--rhos", type=float, nargs="*", default=[0.5, 1.0, 1.5]); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--smoke_cfg", action="store_true"); ap.add_argument("--fixed_hp", action="store_true"); ap.add_argument("--rep_start", type=int, default=0); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    run(a.name, 1 if a.smoke else a.reps, 2 if a.smoke else a.n_rs, a.jobs, [1.0] if a.smoke else a.rhos, a.smoke_cfg or a.fixed_hp, a.smoke or (a.smoke_cfg and not a.fixed_hp), a.rep_start, a.tag)
