"""T1a (frame-free slot jumps) and T1b (frame rotation lower bound), KCNH2, GNM sampler.
T1a: E[#{m : |F°'_m - F°_m| >= delta_S - h}] >= (1/2) sum_m p_m - K P(G^c),  P(exists such m) >= max_m p_m - P(G^c)
T1b: theta(R,R') >= phi1 = angle(u, u+du), du ~ N(0, s^2 var_du I3) isotropic.
     P(phi1 >= x) >= max_t [ P(chi2_2 >= (tan x (|u|+t))^2/var) - P(|N(0,var)| > t) ].
     For a residue b tracked by identity: |R'v'_b - R v_b| >= 2 sin(theta/2) |v_b x n| - |eta_b| (n = rotation axis).
"""
import sys, pathlib
import numpy as np
from scipy.stats import norm, chi2
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src/experiments"))
from channel_ml.coord_feat import load_structure
from tda.gnm import GNMModel

K = 37
xyz, aa, ci_of, _, _ = load_structure("KCNH2")
g = GNMModel(xyz, cutoff=7.5); A1 = g._inv_sqrt_lambda_U
HS = np.concatenate([[0.0], np.geomspace(1e-6, 50, 300)])
sites = [c for c in ci_of if c - 1 in ci_of and c + 1 in ci_of]
# directions for min_n max_b |v_b x n| (grid; reported value minus d_max*eps is a rigorous lower bound)
rng = np.random.default_rng(0); NN = rng.standard_normal((20000, 3)); NN /= np.linalg.norm(NN, axis=1)[:, None]
# covering radius of the random grid (estimated by a second sample)
chk = rng.standard_normal((20000, 3)); chk /= np.linalg.norm(chk, axis=1)[:, None]
EPS = np.arccos(np.clip((chk @ NN.T).max(1), -1, 1)).max()


def swap_lb(a, sig, vk):
    return max(0.0, (norm.cdf(-(a + HS) / sig) - chi2.sf(HS / vk, 3)).max())


def phi1_lb(x, nu, var):
    ts = np.linspace(0, 6 * np.sqrt(var), 200)
    return max(0.0, (chi2.sf((np.tan(x) * (nu + ts)) ** 2 / var, 2) - 2 * norm.sf(ts / np.sqrt(var))).max())


def run(rho0, h):
    s = g.scale_for_rmsd(rho0); A = s * A1
    E, P1, J, F = [], [], [], []
    for c in sites:
        ci = ci_of[c]; B = A - A[ci]
        v = xyz - xyz[ci]; d = np.linalg.norm(v, axis=1); o = np.argsort(d); o = o[o != ci]; top = o[:K]; dK = d[top[-1]]
        p = []
        for m in range(K - 1):
            j, k = top[m], top[m + 1]
            Gjj, Gkk, Gjk = B[j] @ B[j], B[k] @ B[k], B[j] @ B[k]
            sig = 2 * np.sqrt(max(d[k] ** 2 * Gkk + d[j] ** 2 * Gjj - 2 * (v[k] @ v[j]) * Gjk, 1e-300))
            p.append(swap_lb(d[k] ** 2 - d[j] ** 2, sig, Gkk))
        p = np.array(p)
        var = np.einsum("ij,ij->i", B, B)
        inS = o[d[o] <= dK + 2 * h]; out = o[d[o] > dK + 2 * h]
        pbad = chi2.sf(h ** 2 / var[inS], 3).sum() + chi2.sf((d[out] - dK - h) ** 2 / var[out], 3).sum()
        P = xyz[inS]; D = np.linalg.norm(P[:, None] - P[None], axis=2); np.fill_diagonal(D, np.inf)
        E.append(p.sum() / 2 - K * pbad); P1.append(p.max() - pbad); J.append(D.min() - h)
        # T1b
        im, ip = ci_of[c - 1], ci_of[c + 1]; u = xyz[ip] - xyz[im]; var_du = (B[ip] - B[im]) @ (B[ip] - B[im])
        x_half = max(x for x in np.linspace(0, 0.3, 301) if phi1_lb(x, np.linalg.norm(u), var_du) >= 0.5)  # P(theta >= x_half) >= 1/2
        rperp = (np.linalg.norm(np.cross(v[top][None, :, :], NN[:, None, :]), axis=2).max(1)).min() - d[top].max() * EPS
        F.append((x_half, 2 * np.sin(x_half / 2) * rperp))
    E, P1, J, F = map(np.array, (E, P1, J, F))
    q = lambda a: f"5%={np.percentile(a,5):.3f} med={np.median(a):.3f} 95%={np.percentile(a,95):.3f} mean={a.mean():.3f}"
    print(f"rho0={rho0} h={h}  (sites {len(E)})")
    print("  T1a E[#jumps >= J] LB :", q(E)); print("  T1a P(>=1 jump) LB     :", q(P1)); print("  T1a J (A)              :", q(J))
    print("  T1b theta with P>=1/2  :", q(F[:, 0])); print("  T1b 2sin(th/2)*r_perp  :", q(F[:, 1]))


if __name__ == "__main__":
    print(f"direction grid covering radius ~ {EPS:.4f} rad")
    for rho0, h in [(0.2, 1.0), (0.2, 1.5), (0.4, 1.5), (0.6, 1.5), (1.0, 1.5)]:
        run(rho0, h)
