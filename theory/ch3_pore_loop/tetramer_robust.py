"""Prop 3* (robust certificate). For displacement bound h (every point moves <= h relative to a common translation):
 alpha_ax^h = min_p [(dist_l(p) - h)_+^2 - w_p]  over every point that can be in the window (d <= 18 + 2h)
 alpha_c^h  = max_i conn(A_i u A_{i+1}) with every pair distance increased by 2h, A_i = chain-i points with d <= 18 - 2h
 angular arcs computed with ball radii sqrt(alpha+w) + h; winding is constant on the h-neighbourhood.
 certified(h) <=> alpha_c^h < alpha_ax^h and all arcs < 2pi and w != 0 (mod 11).
h* = largest certified h (bisection). Global version: whole assembly, no window."""
import sys, pathlib
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tetramer_check import structure, axis_dist, q, RAD
from tetramer_cert2 import angles, GRID
from tda.gnm import GNMModel


def edge_alpha_h(X, w, h):
    Dm = np.linalg.norm(X[:, None] - X[None], axis=2) + 2 * h
    w1, w2 = w[:, None], w[None, :]
    s1 = (Dm + (w1 - w2) / Dm) / 2; s2 = Dm - s1
    a = np.where((s1 >= 0) & (s2 >= 0), s1 ** 2 - w1, -np.minimum(w1, w2))
    return np.maximum(a, np.maximum(-w1, -w2))


def conn_h(X, w, h):
    E = edge_alpha_h(X, w, h); off = -E.min() + 1.0
    T = minimum_spanning_tree(np.triu(E + off, 1)).toarray()
    return max(T[T > 0].max() - off, (-w).max()) if (T > 0).any() else (-w).max()


def arc_lin(X, w, alpha, h, S):
    ang, rho = angles(X, S); R = np.sqrt(np.maximum(alpha + w, 0)) + h
    if np.any(R >= rho):
        return None
    half = np.arcsin(R / rho); cov = np.zeros(len(GRID), bool)
    for a0, hh in zip(ang, half):
        cov |= np.abs(np.angle(np.exp(1j * (GRID - a0)))) <= hh + 2 * np.pi / len(GRID)
    if cov.all():
        return None
    gaps = np.where(~cov)[0]; cut = GRID[gaps[len(gaps) // 2]]
    return lambda th: np.mod(th - cut, 2 * np.pi)


def cert_h(chains, cand_ax, S, h):
    xyz, w = S["xyz"], S["w"]; n = len(chains)
    if any(len(I) == 0 for I in chains):
        return None
    dl = axis_dist(xyz[cand_ax], S)
    a_ax = (np.maximum(dl - h, 0) ** 2 - w[cand_ax]).min()
    pairs = [np.r_[chains[i], chains[(i + 1) % n]] for i in range(n)]
    a_c = max(conn_h(xyz[J], w[J], h) for J in pairs)
    if not a_c < a_ax:
        return None
    reps = [I[0] for I in chains]; th = angles(xyz[reps], S)[0]; tot = 0.0
    for i, J in enumerate(pairs):
        lin = arc_lin(xyz[J], w[J], a_c, h, S)
        if lin is None:
            return None
        tot += lin(th[(i + 1) % n]) - lin(th[i])
    wn = int(round(tot / (2 * np.pi)))
    if wn == 0 or wn % 11 == 0:
        return None
    return (q(a_ax) - q(a_c)) / 2


def hstar(fn, hmax=3.0, it=14):
    if fn(0.0) is None:
        return np.nan, np.nan
    lo, hi = 0.0, hmax
    if fn(hi) is not None:
        return hi, fn(hi)
    for _ in range(it):
        mid = (lo + hi) / 2
        if fn(mid) is None:
            hi = mid
        else:
            lo = mid
    return lo, fn(0.0)


_S = {}


def local(args):
    name, c = args
    if name not in _S:
        _S[name] = structure(name)
    S = _S[name]; xyz = S["xyz"]; ci = S["ci_of"][c]; d = np.linalg.norm(xyz - xyz[ci], axis=1)

    def fn(h):
        keep = np.where(d <= RAD - 2 * h)[0]; cand = np.where(d <= RAD + 2 * h)[0]
        chains = [keep[S["copy"][keep] == cp] for cp in S["copies"]]
        return cert_h(chains, cand, S, h)
    hs, lb0 = hstar(fn)
    return c, hs, lb0


if __name__ == "__main__":
    for name in ["KCNH2", "Kir2.1"]:
        S = structure(name); chains = [np.where(S["copy"] == cp)[0] for cp in S["copies"]]; allp = np.arange(len(S["xyz"]))
        hg, lbg = hstar(lambda h: cert_h(chains, allp, S, h))
        print(f"== {name}: global h* = {hg:.3f} A (LB at h=0: {lbg:.3f})")
        with ProcessPoolExecutor(11) as ex:
            R = list(ex.map(local, [(name, c) for c in S["ci_of"]], chunksize=16))
        hs = np.array([r[1] for r in R]); ok = ~np.isnan(hs)
        print(f"   local: certified at h=0: {ok.sum()}; h* among them: min {np.nanmin(hs):.3f} med {np.nanmedian(hs):.3f} max {np.nanmax(hs):.3f}")
        for hh in [0.1, 0.2, 0.3, 0.5]:
            print(f"     sites with h* >= {hh}: {(hs[ok] >= hh).sum()}")
        # typical GNM relative displacement scale: max over window of |Delta_p - Delta_c|, rho0 = 0.2
        if name == "KCNH2":
            g = GNMModel(S["xyz"], cutoff=7.5)
            for rho0 in [0.2, 0.5, 1.0]:
                mx = []
                for rep in range(20):
                    Dl = g.sample_fixed_scale(rho0, seed=rep)
                    mx.append(np.linalg.norm(Dl - Dl.mean(0), axis=1).max())
                print(f"   GNM rho0={rho0}: max_p |Delta_p - mean| over whole assembly: med {np.median(mx):.3f}")
