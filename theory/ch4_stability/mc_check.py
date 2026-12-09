"""Monte Carlo falsification check of T1a + empirical PL change + single-toggle effects (KCNH2, GNM rho0=0.2).
Per site and rep: frame-free slot changes (count, min jump), real-frame max slot change, PL sup change on pipeline grid,
#PL membership toggles, and the PL change when membership is held fixed (separates continuous vs toggle parts)."""
import sys, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src/experiments"))
from channel_ml.coord_feat import load_structure, frame
from channel_ml.pl import landscape_layers, FINE
from tda.persistence import compute_persistence
from tda.residue_properties import residue_radius
from tda.gnm import GNMModel

K = 37; RAD = 18.0
xyz, aa, ci_of, _, _ = load_structure("KCNH2")
r2 = np.array([residue_radius(a) ** 2 for a in aa])
GRID = {d: np.arange(FINE[k][0], FINE[k][1] + 1e-9, 0.25) for d, k in enumerate(("h0", "h1", "h2"))}


def plvec(P, w):
    dg = compute_persistence(P, max_dim=2, weights=w)
    return [landscape_layers(np.asarray(dg[d]).reshape(-1, 2), GRID[d], 3) for d in range(3)]


def pldiff(a, b):
    return max(np.abs(x - y).max() for x, y in zip(a, b))


def work(args):
    c, X1s = args
    ci = ci_of[c]; out = []
    d0 = np.linalg.norm(xyz - xyz[ci], axis=1); sel0 = np.where(d0 <= RAD)[0]
    o0 = np.argsort(d0); o0 = o0[o0 != ci][:K]; R0 = frame(xyz, ci_of, c)
    F0 = (xyz[o0] - xyz[ci]); Fr0 = F0 @ R0.T
    L0 = plvec(xyz[sel0], r2[sel0])
    for X1 in X1s:
        d1 = np.linalg.norm(X1 - X1[ci], axis=1); sel1 = np.where(d1 <= RAD)[0]
        o1 = np.argsort(d1); o1 = o1[o1 != ci][:K]; R1 = frame(X1, ci_of, c)
        ch = o1 != o0
        F1 = X1[o1] - X1[ci]
        jumps = np.linalg.norm(F1 - F0, axis=1)
        Fr1 = F1 @ R1.T; jr = np.linalg.norm(Fr1 - Fr0, axis=1)
        L1 = plvec(X1[sel1], r2[sel1]); Lfix = plvec(X1[sel0], r2[sel0])
        tog = len(np.setxor1d(sel0, sel1))
        out.append((ch.sum(), jumps[ch].min() if ch.any() else np.nan, jumps[~ch].max() if (~ch).any() else np.nan,
                    jr.max(), jr[~ch].max() if (~ch).any() else np.nan, pldiff(L1, L0), pldiff(Lfix, L0), tog))
    return c, out


if __name__ == "__main__":
    g = GNMModel(xyz, cutoff=7.5)
    reps = [xyz + g.sample_fixed_scale(0.2, seed=1000 * 0 + r) for r in range(5)]
    sites = [c for c in ci_of if c - 1 in ci_of and c + 1 in ci_of]
    with ProcessPoolExecutor(11) as ex:
        res = list(ex.map(work, [(c, reps) for c in sites], chunksize=8))
    A = np.array([row for _, rows in res for row in rows], dtype=float)
    names = ["#changed slots (frame-free)", "min jump of changed slot (A)", "max move of unchanged slot (A, frame-free)",
             "max slot change real frame (A)", "max unchanged-slot change real frame (A)", "PL sup change, reselect (A)",
             "PL sup change, membership fixed (A)", "#PL membership toggles"]
    for i, n in enumerate(names):
        a = A[:, i]; a = a[~np.isnan(a)]
        print(f"{n:<44} 5%={np.percentile(a,5):.3f} med={np.median(a):.3f} 95%={np.percentile(a,95):.3f} mean={a.mean():.3f} max={a.max():.3f}")
    print("P(>=1 changed slot) =", np.mean(A[:, 0] > 0))
    np.save(pathlib.Path(__file__).with_name("mc_check.npy"), A)
