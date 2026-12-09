"""Prop 1* (no symmetry needed): cyclic chains A_0..A_{n-1} around axis l.
alpha_c = max_i conn_alpha(A_i u A_{i+1}); alpha_ax = min over cloud (dist_l^2 - r^2).
If alpha_c < alpha_ax and each pair union at alpha_c misses some half-plane bounded by l (angular coverage < 2pi),
then Delta theta_i (representative a_i -> a_{i+1}, measured inside the pair's arc) is path independent and
w = sum Delta theta_i / 2pi; w != 0 (and 11 does not divide w) => H1 bar [<= alpha_c, >= alpha_ax)."""
import sys, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tetramer_check import structure, conn_alpha, axis_dist, q, RAD, D
from tda.persistence import compute_persistence

GRID = np.linspace(-np.pi, np.pi, 7200, endpoint=False)


def frame(S):
    ax = S["ax"]; e1 = np.cross(ax, [1, 0, 0]); e1 = e1 if np.linalg.norm(e1) > .1 else np.cross(ax, [0, 1, 0]); e1 /= np.linalg.norm(e1)
    return e1, np.cross(ax, e1)


def angles(X, S):
    e1, e2 = frame(S); V = X - S["p0"]; V = V - np.outer(V @ S["ax"], S["ax"])
    return np.arctan2(V @ e2, V @ e1), np.linalg.norm(V, axis=1)


def pair_lin(X, w, alpha, S):
    """returns lin(theta) function cut at a gap of the angular coverage, or None if coverage is full."""
    ang, rho = angles(X, S); R = np.sqrt(np.maximum(alpha + w, 0))
    if np.any(R >= rho):
        return None
    half = np.arcsin(R / rho); cov = np.zeros(len(GRID), bool)
    for a0, h in zip(ang, half):
        cov |= np.abs(np.angle(np.exp(1j * (GRID - a0)))) <= h + 2 * np.pi / len(GRID)
    if cov.all():
        return None
    gaps = np.where(~cov)[0]; cut = GRID[gaps[len(gaps) // 2]]
    return lambda th: np.mod(th - cut, 2 * np.pi)


def certify(idx_by_chain, S):
    xyz, w = S["xyz"], S["w"]; n = len(idx_by_chain)
    if any(len(I) == 0 for I in idx_by_chain):
        return None
    a_c = max(conn_alpha(xyz[np.r_[idx_by_chain[i], idx_by_chain[(i + 1) % n]]], w[np.r_[idx_by_chain[i], idx_by_chain[(i + 1) % n]]]) for i in range(n))
    reps = [I[0] for I in idx_by_chain]; th = angles(xyz[reps], S)[0]; tot = 0.0
    for i in range(n):
        J = np.r_[idx_by_chain[i], idx_by_chain[(i + 1) % n]]
        lin = pair_lin(xyz[J], w[J], a_c, S)
        if lin is None:
            return dict(a_c=a_c, w=None)
        d = lin(th[(i + 1) % n]) - lin(th[i]); tot += d
    wn = tot / (2 * np.pi)
    return dict(a_c=a_c, w=int(round(wn)), wraw=wn)


_S = {}


def local(args):
    name, c = args
    if name not in _S:
        _S[name] = structure(name)
    S = _S[name]; xyz, w = S["xyz"], S["w"]; ci = S["ci_of"][c]
    Pc = np.where(np.linalg.norm(xyz - xyz[ci], axis=1) <= RAD)[0]
    a_ax = (axis_dist(xyz[Pc], S) ** 2 - w[Pc]).min()
    chains = [Pc[S["copy"][Pc] == cp] for cp in S["copies"]]
    cert = certify(chains, S)
    out = dict(c=c, dax=axis_dist(xyz[[ci]], S)[0], a_ax=a_ax, LB=np.nan, w=None)
    if cert is not None and cert["w"] is not None:
        out["w"] = cert["w"]; out["wraw"] = cert["wraw"]
        if cert["a_c"] < a_ax and cert["w"] != 0 and cert["w"] % 11 != 0:
            out["LB"] = (q(a_ax) - q(cert["a_c"])) / 2
    dg = compute_persistence(xyz[Pc], max_dim=1, weights=w[Pc]); h1 = np.asarray(dg[1]).reshape(-1, 2)
    out["maxL1"] = ((h1[:, 1] - h1[:, 0]) / 2).max() if len(h1) else 0.0
    return out


if __name__ == "__main__":
    for name in ["KCNH2", "Kir2.1"]:
        S = structure(name); xyz, w = S["xyz"], S["w"]
        chains = [np.where(S["copy"] == cp)[0] for cp in S["copies"]]
        cg = certify(chains, S); a_ax = (axis_dist(xyz, S) ** 2 - w).min()
        print(f"== {name} global: alpha_c={cg['a_c']:.3f} (t={q(cg['a_c']):.3f}), alpha_ax={a_ax:.3f} (t={q(a_ax):.3f}), winding={cg['w']} (raw {cg.get('wraw', float('nan')):.4f}), "
              f"LB={(q(a_ax)-q(cg['a_c']))/2:.3f}")
        with ProcessPoolExecutor(11) as ex:
            R = list(ex.map(local, [(name, c) for c in S["ci_of"]], chunksize=16))
        LB = np.array([r["LB"] for r in R], float); mx = np.array([r["maxL1"] for r in R]); dax = np.array([r["dax"] for r in R]); ok = ~np.isnan(LB)
        ws = [r["w"] for r in R if r["w"] is not None]; raws = [r["wraw"] for r in R if r["w"] is not None]
        print(f"   sites {len(R)}; certified {ok.sum()}; windings seen {sorted(set(ws))}; max |raw - int| {max(abs(a-round(a)) for a in raws) if raws else 0:.2e}")
        if ok.any():
            print(f"   LB med {np.median(LB[ok]):.3f} 5% {np.percentile(LB[ok],5):.3f} 95% {np.percentile(LB[ok],95):.3f}; violations {(mx[ok] < LB[ok]-1e-6).sum()}; "
                  f"certified axis dist max {dax[ok].max():.1f}, uncertified min {dax[~ok].min():.1f}")
            print(f"   actual max lambda1: certified med {np.median(mx[ok]):.3f}, uncertified med {np.median(mx[~ok]):.3f}")
        d = D.load(name); pos = np.array(d.pos).astype(int); y = np.array(d.y); cmap = {r["c"]: not np.isnan(r["LB"]) for r in R}
        keep = np.array([p in cmap for p in pos]); ce = np.array([cmap[p] for p in pos[keep]]); yy = y[keep]
        print(f"   labels: certified sites pos rate {yy[ce].mean():.3f} (variants {ce.sum()}, positions {len(set(pos[keep][ce]))}); others {yy[~ce].mean():.3f}")
