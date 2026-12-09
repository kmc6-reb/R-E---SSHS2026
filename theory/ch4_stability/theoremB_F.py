"""Theorem B for the real coordinate feature F (with frame) + P(some jump) close to 1.

Event G (h): |eta_a| <= h for a in S = {d_a <= d_K + 2h}; |eta_a| < d_a - d_K - h for a outside S.
Event Fr (hu, hw): |du| <= hu, |dw| <= hw  (du = eta_{c+1} - eta_{c-1}, dw = eta_{c+1} + eta_{c-1}).
On Fr: phi1 <= arcsin(hu/|u|), phi2 <= arcsin((hw + |w| sin phi1)/|v_perp|),
       cos theta >= (cos phi1 + cos phi2 + cos phi1 cos phi2 - 4 sin^2(phi1/2) - 1)/2  =>  theta <= theta0.
On G: slot m old occupant b, new a satisfy |d_a - d_b| <= 2h (order-statistic argument).
On G & Fr: |F'_m - F_m| >= |x_a - x_b| - h - 2 sin(theta0/2) d_a  >=  J_F := min over admissible pairs.
 E[#slots jumping >= J_F] >= (1/2) sum p_m - K (P(G^c) + P(Fr^c))
 P(exists slot jumping >= J_F) >= 1 - P_noflip - P(G^c) - P(Fr^c),
 P_noflip <= P(L_m >= -a_m - hq^2 for all m in M) + P(exists k in M_k : |eta_k| > hq)   [MVN orthant, Genz, numerical]
"""
import sys, pathlib
import numpy as np
from scipy.stats import norm, chi2, multivariate_normal
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src/experiments"))
from channel_ml.coord_feat import load_structure
from tda.gnm import GNMModel

K = 37
xyz, aa, ci_of, _, _ = load_structure("KCNH2")
g = GNMModel(xyz, cutoff=7.5); T = g._inv_sqrt_lambda_U
HS = np.concatenate([[0.0], np.geomspace(1e-6, 50, 300)])
sites = [c for c in ci_of if c - 1 in ci_of and c + 1 in ci_of]


def swap_lb(a, sig, vk):
    return max(0.0, (norm.cdf(-(a + HS) / sig) - chi2.sf(HS / vk, 3)).max())


def site(c, s, h, qf, hq, Mmax=12):
    ci = ci_of[c]; B = s * (T - T[ci])                      # rows: eta_i = B_i . Z^(a) per axis
    v = xyz - xyz[ci]; d = np.linalg.norm(v, axis=1); o = np.argsort(d); o = o[o != ci]; top = o[:K]; dK = d[top[-1]]
    var = np.einsum("ij,ij->i", B, B)
    p, coef, tm, ks = [], [], [], []
    for m in range(K - 1):
        j, k = top[m], top[m + 1]
        Gjj, Gkk, Gjk = var[j], var[k], B[j] @ B[k]
        sig = 2 * np.sqrt(max(d[k] ** 2 * Gkk + d[j] ** 2 * Gjj - 2 * (v[k] @ v[j]) * Gjk, 1e-300))
        a = d[k] ** 2 - d[j] ** 2
        p.append(swap_lb(a, sig, Gkk))
        # L_m = sum_axes c_m^(ax) . Z^(ax),  c_m^(ax) = 2 (v_k^ax B_k - v_j^ax B_j)
        coef.append(np.concatenate([2 * (v[k][ax] * B[k] - v[j][ax] * B[j]) for ax in range(3)]))
        tm.append((a + hq ** 2) / sig); ks.append(k)
    p = np.array(p); coef = np.array(coef); tm = np.array(tm)
    # good events
    inS = o[d[o] <= dK + 2 * h]; out = o[d[o] > dK + 2 * h]
    pG = chi2.sf(h ** 2 / var[inS], 3).sum() + chi2.sf((d[out] - dK - h) ** 2 / var[out], 3).sum()
    im, ip = ci_of[c - 1], ci_of[c + 1]
    u = xyz[ip] - xyz[im]; w = v[im] + v[ip]; vp = w - (w @ u) / (u @ u) * u
    vdu = (B[ip] - B[im]) @ (B[ip] - B[im]); vdw = (B[ip] + B[im]) @ (B[ip] + B[im])
    q = chi2.isf(qf, 3); hu, hw = np.sqrt(q * vdu), np.sqrt(q * vdw); pF = 2 * qf
    f1 = np.arcsin(min(1, hu / np.linalg.norm(u))); f2 = np.arcsin(min(1, (hw + np.linalg.norm(w) * np.sin(f1)) / np.linalg.norm(vp)))
    cth = (np.cos(f1) + np.cos(f2) + np.cos(f1) * np.cos(f2) - 4 * np.sin(f1 / 2) ** 2 - 1) / 2
    th0 = np.arccos(np.clip(cth, -1, 1))
    # J_F over admissible pairs (a != b in S, |d_a - d_b| <= 2h)
    P = xyz[inS]; dd = d[inS]
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    adm = (np.abs(dd[:, None] - dd[None]) <= 2 * h) & ~np.eye(len(inS), dtype=bool)
    JF = (D - 2 * np.sin(th0 / 2) * dd[:, None])[adm].min() - h     # row = a (new occupant), col = b
    Jfree = D[adm].min() - h
    # P(no flip) upper bound with the Mmax most likely pairs
    sel = np.argsort(tm)[:Mmax]
    Cv = coef[sel] @ coef[sel].T; sd = np.sqrt(np.diag(Cv)); R = Cv / np.outer(sd, sd)
    # P(L_m >= -t_m sig_m for all m) = P(Y <= t for all) with Y = -L/sd ~ N(0, R)
    pno = multivariate_normal(mean=np.zeros(len(sel)), cov=R + 1e-12 * np.eye(len(sel)), allow_singular=True).cdf(tm[sel])
    pq = chi2.sf(hq ** 2 / var[np.array(ks)[sel]], 3).sum()
    return dict(E=p.sum() / 2 - K * (pG + pF), P1=1 - pno - pq - pG - pF, JF=JF, Jfree=Jfree, th0=th0, pG=pG, pF=pF, pno=pno, pq=pq,
                single=p.max() - pG - pF, P1free=1 - pno - pq - pG)


def run(rho0, h, qf, hq):
    s = g.scale_for_rmsd(rho0)
    R = [site(c, s, h, qf, hq) for c in sites]
    qq = lambda key: (lambda a: f"5%={np.percentile(a,5):.3f} med={np.median(a):.3f} 95%={np.percentile(a,95):.3f} min={a.min():.3f}")(np.array([r[key] for r in R]))
    print(f"rho0={rho0} h={h} qf={qf} hq={hq}  sites={len(R)}")
    for key, lab in [("JF", "J_F (real frame) A"), ("Jfree", "J (frame-free, near-equidistant pairs) A"), ("th0", "theta0 rad"),
                     ("E", "E[#jumps >= J_F] LB"), ("single", "P(jump) LB, single pair"), ("P1", "P(jump) LB, MVN"), ("P1free", "P(jump>=J) LB, MVN, frame-free F°"),
                     ("pno", "P(no flip) UB (MVN part)"), ("pG", "P(G^c)"), ("pF", "P(Fr^c)"), ("pq", "P(|eta|>hq)")]:
        print(f"  {lab:<42} {qq(key)}")
    print(f"  frac sites with J_F>0: {np.mean([r['JF'] > 0 for r in R]):.3f}")


if __name__ == "__main__":
    run(0.2, 0.7, 0.02, 0.7)
    run(0.4, 1.3, 0.02, 1.3)
