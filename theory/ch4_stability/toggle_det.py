"""(1) Deterministic theorem numbers: per site, consecutive gaps g_m, chord |x_j - x_k|, PL bound g+2sqrt(r g).
(2) Single-toggle certificate at the native structure: for each shell point (|d-18|<=0.3) toggle it alone and compute
    PL sup change per homology dimension on the pipeline grid."""
import sys, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src/experiments"))
from channel_ml.coord_feat import load_structure
from channel_ml.pl import landscape_layers, FINE
from tda.persistence import compute_persistence
from tda.residue_properties import residue_radius

K = 37; RAD = 18.0; BAND = 0.3
xyz, aa, ci_of, _, _ = load_structure("KCNH2")
rr = np.array([residue_radius(a) for a in aa]); r2 = rr ** 2
GRID = {d: np.arange(FINE[k][0], FINE[k][1] + 1e-9, 0.25) for d, k in enumerate(("h0", "h1", "h2"))}


def plvec(idx):
    dg = compute_persistence(xyz[idx], max_dim=2, weights=r2[idx])
    return [landscape_layers(np.asarray(dg[d]).reshape(-1, 2), GRID[d], 3) for d in range(3)]


def work(c):
    ci = ci_of[c]; d = np.linalg.norm(xyz - xyz[ci], axis=1); o = np.argsort(d); o = o[o != ci]; top = o[:K]
    gaps = np.diff(d[top]); chords = np.linalg.norm(xyz[top[1:]] - xyz[top[:-1]], axis=1)
    frame_ids = {ci_of[c - 1], ci_of[c + 1]}
    ok = np.array([top[m + 1] not in frame_ids for m in range(K - 1)])
    sel = np.where(d <= RAD)[0]; base = plvec(sel)
    shell = np.where(np.abs(d - RAD) <= BAND)[0]
    tog = []
    for p in shell:
        new = np.setdiff1d(sel, [p]) if p in sel else np.union1d(sel, [p])
        L = plvec(new); tog.append([np.abs(L[k] - base[k]).max() for k in range(3)])
    rmax = rr[sel].max()
    return gaps[ok], chords[ok], rmax, np.array(tog).reshape(-1, 3)


if __name__ == "__main__":
    sites = [c for c in ci_of if c - 1 in ci_of and c + 1 in ci_of]
    with ProcessPoolExecutor(11) as ex:
        res = list(ex.map(work, sites, chunksize=8))
    gmin = np.array([r[0].min() for r in res]); ch_at = np.array([r[1][r[0].argmin()] for r in res]); rmax = np.array([r[2] for r in res])
    plb = gmin + 2 * np.sqrt(rmax * gmin)
    q = lambda a: f"5%={np.percentile(a,5):.4f} med={np.median(a):.4f} 95%={np.percentile(a,95):.4f} max={a.max():.4f}"
    print("min consecutive gap g* (A)            ", q(gmin))
    print("chord |x_j-x_k| at g* (A)              ", q(ch_at))
    print("coord jump LB  chord - g*  (A)         ", q(ch_at - gmin))
    print("PL bound g*+2sqrt(r g*) (A)            ", q(plb))
    print("ratio jumpLB / PLbound                 ", q((ch_at - gmin) / plb))
    nfrag = np.array([(r[0] < 0.2).sum() for r in res]); print("#pairs with g<0.2 per site             ", q(nfrag.astype(float)))
    allc = np.concatenate([r[1] for r in res]); print("all consecutive chords (A)             ", q(allc))
    T = np.concatenate([r[3] for r in res]); print("shell points toggled:", len(T), " per site med", np.median([len(r[3]) for r in res]))
    for k in range(3):
        print(f"  toggle H{k} sup change                ", q(T[:, k]), f" frac>0.5: {np.mean(T[:,k]>0.5):.3f}  frac==0: {np.mean(T[:,k]<1e-9):.3f}")
    tot = T.max(1); print("  toggle overall                       ", q(tot), f" frac>0.5: {np.mean(tot>0.5):.3f} frac>1: {np.mean(tot>1):.3f}")
    np.save(pathlib.Path(__file__).with_name("toggle.npy"), T)
