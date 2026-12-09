"""Tetramer pore propositions: constants on real structures (KCNH2 5VA2 generated assembly, Kir2.1 7ZDZ chains A-D).
 1. symmetry: rotation g mapping copy i -> copy i+1 (Kabsch on matched residues), axis l, max deviation delta
 2. global: alpha_c(A u gA) (weighted union-of-balls connectivity), alpha_ax(P) = min(dist_l^2 - r^2); sector condition
 3. local (per site in reference copy): Q_c orbit-closed subset of P_c, alpha_c(Q_c), alpha_ax(P_c), predicted lower bound
    (q(alpha_ax) - q(alpha_c))/2 on max lambda_1^{H1}, vs actual max lambda_1^{H1} of the local weighted alpha PL
 4. label vs axis distance
Weights: wild-type residue radius^2 (symmetric). t = signed sqrt of alpha."""
import sys, pathlib
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from concurrent.futures import ProcessPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src/experiments"))
from channel_ml.coord_feat import load_structure
from channel_ml import data as D
from tda.residue_properties import residue_radius
from tda.persistence import compute_persistence

RAD = 18.0
q = lambda a: np.sign(a) * np.sqrt(np.abs(a))


def kabsch(Pa, Pb):
    ca, cb = Pa.mean(0), Pb.mean(0); H = (Pa - ca).T @ (Pb - cb); U, S, Vt = np.linalg.svd(H)
    dd = np.sign(np.linalg.det(Vt.T @ U.T)); Rm = Vt.T @ np.diag([1, 1, dd]) @ U.T
    return Rm, cb - Rm @ ca


def edge_alpha(X, w):
    """weighted touching value for all pairs: smallest alpha with B(x_i, sqrt(alpha+w_i)) n B(x_j, ...) != empty."""
    Dm = np.linalg.norm(X[:, None] - X[None], axis=2)
    w1, w2 = w[:, None], w[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        s1 = (Dm + (w1 - w2) / np.where(Dm > 0, Dm, 1)) / 2; s2 = Dm - s1
        a = s1 ** 2 - w1
    a = np.where((s1 >= 0) & (s2 >= 0), a, -np.minimum(w1, w2))
    return np.maximum(a, np.maximum(-w1, -w2))


def conn_alpha(X, w):
    """minimal alpha at which the weighted union of balls of X is path-connected (MST bottleneck)."""
    if len(X) == 1:
        return -w[0]
    E = edge_alpha(X, w); off = -E.min() + 1.0
    T = minimum_spanning_tree(np.triu(E + off, 1)).toarray()
    return max(T[T > 0].max() - off, (-w).max())


def sector_ok(X, w, alpha, axis_pt, axis_dir):
    """True if the union of balls at alpha misses some half-plane bounded by the axis (angular coverage < 2 pi)."""
    e1 = np.cross(axis_dir, [1, 0, 0]); e1 = e1 if np.linalg.norm(e1) > 0.1 else np.cross(axis_dir, [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(axis_dir, e1)
    V = X - axis_pt; V = V - np.outer(V @ axis_dir, axis_dir); rho = np.linalg.norm(V, axis=1); ang = np.arctan2(V @ e2, V @ e1)
    R = np.sqrt(np.maximum(alpha + w, 0))
    if np.any(R >= rho):
        return False
    half = np.arcsin(R / rho); grid = np.linspace(-np.pi, np.pi, 3600, endpoint=False)
    cov = np.zeros_like(grid, dtype=bool)
    for a0, h in zip(ang, half):
        dlt = np.angle(np.exp(1j * (grid - a0))); cov |= np.abs(dlt) <= h + 1e-3
    return not cov.all()


def structure(name):
    xyz, aa, ci_of, copy, res = load_structure(name)
    copies = sorted(set(copy)); w = np.array([residue_radius(a) ** 2 for a in aa])
    idx = {(c, r): i for i, (c, r) in enumerate(zip(copy, res))}
    common = sorted(set.intersection(*[set(res[copy == c]) for c in copies]))
    M = np.array([[idx[(c, r)] for r in common] for c in copies])  # copies x residues
    # find cyclic order: g maps copy0 -> its nearest-rotation neighbour
    best = None
    for j in range(1, len(copies)):
        Rm, tv = kabsch(xyz[M[0]], xyz[M[j]])
        ang = np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1)))
        if abs(ang - 360 / len(copies)) < 20 and (best is None or abs(ang - 90) < best[0]):
            best = (abs(ang - 90), j, Rm, tv)
    _, j1, Rm, tv = best
    # axis of rotation
    evals, evecs = np.linalg.eig(Rm); ax = np.real(evecs[:, np.argmin(np.abs(evals - 1))]); ax /= np.linalg.norm(ax)
    p0 = np.linalg.lstsq(np.eye(3) - Rm, tv - (tv @ ax) * ax, rcond=None)[0]
    # order copies by applying g repeatedly
    order = [0]; cur = xyz[M[0]]
    for _ in range(len(copies) - 1):
        cur = cur @ Rm.T + tv; dev = [np.abs(cur - xyz[M[k]]).max() for k in range(len(copies))]; order.append(int(np.argmin(dev)))
    devs = []; cur = xyz[M[order[0]]]
    for k in range(1, len(copies) + 1):
        cur = cur @ Rm.T + tv; devs.append(np.linalg.norm(cur - xyz[M[order[k % len(copies)]]], axis=1).max())
    return dict(xyz=xyz, w=w, ci_of=ci_of, copy=copy, res=res, copies=[copies[o] for o in order], M=M[order], common=common,
                ax=ax, p0=p0, delta=max(devs), n=len(copies), idx=idx)


def axis_dist(X, S):
    V = X - S["p0"]; V = V - np.outer(V @ S["ax"], S["ax"]); return np.linalg.norm(V, axis=1)


_S = {}


def local(args):
    name, c = args
    if name not in _S:
        _S[name] = structure(name)
    S = _S[name]; xyz, w = S["xyz"], S["w"]; ci = S["ci_of"][c]
    d = np.linalg.norm(xyz - xyz[ci], axis=1); Pc = np.where(d <= RAD)[0]
    # orbit-closed subset: residues r (common) whose copies are all in P_c
    inPc = np.zeros(len(xyz), bool); inPc[Pc] = True
    cols = np.where(inPc[S["M"]].all(0))[0]
    a_ax = (axis_dist(xyz[Pc], S) ** 2 - w[Pc]).min()
    dax = axis_dist(xyz[[ci]], S)[0]
    out = dict(c=c, dax=dax, nQ=len(cols))
    if len(cols) >= 1:
        A = S["M"][0, cols]; gA = S["M"][1, cols]; AgA = np.r_[A, gA]
        a_c = conn_alpha(xyz[AgA], w[AgA])
        out.update(a_c=a_c, a_ax=a_ax, LB=(q(a_ax) - q(a_c)) / 2 if a_c < a_ax else np.nan,
                   sector=sector_ok(xyz[AgA], w[AgA], a_c, S["p0"], S["ax"]) if a_c < a_ax else False)
    else:
        out.update(a_c=np.nan, a_ax=a_ax, LB=np.nan, sector=False)
    dg = compute_persistence(xyz[Pc], max_dim=1, weights=w[Pc])
    h1 = np.asarray(dg[1]).reshape(-1, 2)
    out["maxL1"] = ((h1[:, 1] - h1[:, 0]) / 2).max() if len(h1) else 0.0
    return out


if __name__ == "__main__":
    for name in ["KCNH2", "Kir2.1"]:
        S = structure(name)
        xyz, w = S["xyz"], S["w"]
        A = S["M"][0]; gA = S["M"][1]; AgA = np.r_[A, gA]
        a_c = conn_alpha(xyz[AgA], w[AgA]); a_ax = (axis_dist(xyz, S) ** 2 - w).min()
        print(f"== {name}: copies {S['copies']}, n={S['n']}, common residues {len(S['common'])}, symmetry max deviation delta={S['delta']:.4f} A")
        print(f"   global: alpha_c={a_c:.3f} (t={q(a_c):.3f}), alpha_ax={a_ax:.3f} (t={q(a_ax):.3f}), "
              f"min axis dist {axis_dist(xyz, S).min():.2f} A, bound (t_ax-t_c)/2 = {(q(a_ax)-q(a_c))/2:.3f}, sector={sector_ok(xyz[AgA], w[AgA], a_c, S['p0'], S['ax'])}")
        sites = [c for c in S["ci_of"]]
        with ProcessPoolExecutor(11) as ex:
            R = list(ex.map(local, [(name, c) for c in sites], chunksize=16))
        LB = np.array([r["LB"] for r in R], float); mx = np.array([r["maxL1"] for r in R]); dax = np.array([r["dax"] for r in R]); sec = np.array([r["sector"] for r in R])
        ok = ~np.isnan(LB)
        print(f"   sites {len(R)}; with a ring certificate (alpha_c(Q_c) < alpha_ax(P_c)): {ok.sum()} ; sector cond. holds: {sec.sum()}")
        if ok.any():
            print(f"   LB on max lambda1 (t units, A): med {np.median(LB[ok]):.3f}, 5% {np.percentile(LB[ok],5):.3f}, 95% {np.percentile(LB[ok],95):.3f}")
            print(f"   violations actual < LB: {(mx[ok] < LB[ok] - 1e-6).sum()} ;  actual max lambda1 at certified sites med {np.median(mx[ok]):.3f}, others med {np.median(mx[~ok]):.3f}")
            print(f"   axis distance of certified sites: max {dax[ok].max():.1f} A; of others: min {dax[~ok].min():.1f} A")
        # labels
        d = D.load(name); pos = np.array(d.pos).astype(int); y = np.array(d.y)
        dmap = {r["c"]: (r["dax"], not np.isnan(r["LB"])) for r in R}
        keep = np.array([p in dmap for p in pos])
        dv = np.array([dmap[p][0] for p in pos[keep]]); cert = np.array([dmap[p][1] for p in pos[keep]]); yy = y[keep]
        print(f"   labels: n={keep.sum()} (pos rate {yy.mean():.3f}); certified-ring sites pos rate {yy[cert].mean() if cert.any() else float('nan'):.3f} (n={cert.sum()}), others {yy[~cert].mean():.3f}")
        for lo, hi in [(0, 10), (10, 15), (15, 20), (20, 30), (30, 99)]:
            m = (dv >= lo) & (dv < hi)
            if m.any():
                print(f"     axis dist [{lo},{hi}) A: n={m.sum()} pos rate {yy[m].mean():.3f}")
