"""Route R2: find noise levels rho0 where (coordinate LB) > (PL UB), neighbour reselection included.

Events (union bound):
  E_h : |eta_i| <= h for all i with d_i <= RAD + h   (eta = displacement relative to c)
        and |eta_i| < d_i - RAD for points farther (cannot enter).            -> P(E_h^c) <= delta_h
  On E_h, the new 18 A set is X_T = core + T, T subset of band N = {|d_i - RAD| <= h}.
PL UB (grid norm, pipeline features):
  ||lam(X'_T) - lam(X)|| <= max_T [ B(X_T, h) + ||lam(X_T) - lam(X)||_grid ],
  B(Y, h) = max( max_endpoints omega(psi_e; h) [or half t-length if psi-length <= 2h], (1/2) omega_g(2h) ).
Coordinate LB: theorem 4.8 with frame (J_F), probability P1 from theoremB_F-type MVN bound.
"""
import sys, pathlib, itertools
import numpy as np
from scipy.stats import norm, chi2, multivariate_normal
from concurrent.futures import ProcessPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src/experiments"))
from channel_ml.coord_feat import load_structure
from channel_ml.pl import landscape_layers, FINE
from tda.gnm import GNMModel
from tda.residue_properties import residue_radius
import gudhi

K = 37; RAD = 18.0; NMAX = 5
xyz, aa, ci_of, _, _ = load_structure("KCNH2")
rr = np.array([residue_radius(a) for a in aa]); w2 = rr ** 2
gm = GNMModel(xyz, cutoff=7.5); T = gm._inv_sqrt_lambda_U
sites = [c for c in ci_of if c - 1 in ci_of and c + 1 in ci_of]
GRID = {d: np.arange(FINE[k][0], FINE[k][1] + 1e-9, 0.25) for d, k in enumerate(("h0", "h1", "h2"))}
HS = np.concatenate([[0.0], np.geomspace(1e-6, 50, 300)])
q = lambda a: np.sign(a) * np.sqrt(np.abs(a))


def pers(idx):
    st = gudhi.AlphaComplex(points=xyz[idx], weights=w2[idx]).create_simplex_tree(); st.compute_persistence()
    bars = [(dm, b, e) for dm, (b, e) in st.persistence() if dm <= 2 and not np.isinf(e)]
    lam = [landscape_layers(np.array([(q(b), q(e)) for dm, b, e in bars if dm == k]).reshape(-1, 2), GRID[k], 3) for k in range(3)]
    return bars, lam


def Bbound(bars, W, h):
    g = lambda p: q(p * p - W)
    om = lambda p: max(g(p + h) - g(p), g(p) - g(max(p - h, 0.0)))
    B1 = 0.0
    for _, b, e in bars:
        pb, pe = np.sqrt(b + W), np.sqrt(e + W); cost = max(om(pb), om(pe))
        if pe - pb <= 2 * h:
            cost = max(cost, 0.5 * (q(e) - q(b)))
        B1 = max(B1, cost)
    ps = np.linspace(0, 4 * np.sqrt(W), 2000)
    B2 = 0.5 * max(g(p + 2 * h) - g(p) for p in ps)
    return max(B1, B2)


def swap_lb(a, sig, vk):
    return max(0.0, (norm.cdf(-(a + HS) / sig) - chi2.sf(HS / vk, 3)).max())


def site(args):
    c, rho0, dh, dF = args
    s = gm.scale_for_rmsd(rho0)
    ci = ci_of[c]; Bm = s * (T - T[ci]); v = xyz - xyz[ci]; d = np.linalg.norm(v, axis=1)
    var = np.einsum("ij,ij->i", Bm, Bm)
    # ---- h from E_h
    cand = np.where(d <= RAD + 3)[0]; cand = cand[cand != ci]
    hs = np.geomspace(1e-3, 3, 500)
    def fail(h):
        inn = cand[d[cand] <= RAD + h]; out = cand[d[cand] > RAD + h]
        far = np.where(d > RAD + 3)[0]
        return chi2.sf(h * h / var[inn], 3).sum() + chi2.sf((d[out] - RAD) ** 2 / var[out], 3).sum() + chi2.sf((d[far] - RAD) ** 2 / var[far], 3).sum()
    h = hs[np.argmax(np.array([fail(x) for x in hs]) <= dh)]
    # ---- PL UB with reselection
    core = np.where(d < RAD - h)[0]; band = np.where(np.abs(d - RAD) <= h)[0]
    sel0 = np.where(d <= RAD)[0]
    bars0, lam0 = pers(sel0)
    if len(band) > NMAX:
        PLUB = np.nan
    else:
        PLUB = 0.0
        for k in range(len(band) + 1):
            for Tset in itertools.combinations(band, k):
                idx = np.union1d(core, np.array(Tset, dtype=int))
                if np.array_equal(idx, sel0):
                    bars, lam = bars0, lam0
                else:
                    bars, lam = pers(idx)
                Dt = max(np.abs(lam[j] - lam0[j]).max() for j in range(3))
                PLUB = max(PLUB, Bbound(bars, w2[idx].max(), h) + Dt)
    Bfix = Bbound(bars0, w2[sel0].max(), h)
    # ---- coordinate LB (theorem 4.8 with frame), same h
    o = np.argsort(d); o = o[o != ci]; top = o[:K]; dK = d[top[-1]]
    p, coef, tm, ks = [], [], [], []
    for m in range(K - 1):
        j, k = top[m], top[m + 1]
        sig = 2 * np.sqrt(max(d[k] ** 2 * var[k] + d[j] ** 2 * var[j] - 2 * (v[k] @ v[j]) * (Bm[j] @ Bm[k]), 1e-300))
        a = d[k] ** 2 - d[j] ** 2
        p.append(swap_lb(a, sig, var[k]))
        coef.append(np.concatenate([2 * (v[k][ax] * Bm[k] - v[j][ax] * Bm[j]) for ax in range(3)]))
        tm.append((a + h ** 2) / sig); ks.append(k)
    coef = np.array(coef); tm = np.array(tm)
    im, ip = ci_of[c - 1], ci_of[c + 1]
    u = xyz[ip] - xyz[im]; ww = v[im] + v[ip]; vp = ww - (ww @ u) / (u @ u) * u
    vdu = (Bm[ip] - Bm[im]) @ (Bm[ip] - Bm[im]); vdw = (Bm[ip] + Bm[im]) @ (Bm[ip] + Bm[im])
    qq = chi2.isf(dF / 2, 3); hu, hw = np.sqrt(qq * vdu), np.sqrt(qq * vdw)
    f1 = np.arcsin(min(1, hu / np.linalg.norm(u))); f2 = np.arcsin(min(1, (hw + np.linalg.norm(ww) * np.sin(f1)) / np.linalg.norm(vp)))
    cth = (np.cos(f1) + np.cos(f2) + np.cos(f1) * np.cos(f2) - 4 * np.sin(f1 / 2) ** 2 - 1) / 2
    th0 = np.arccos(np.clip(cth, -1, 1))
    inS = o[d[o] <= dK + 2 * h]; P = xyz[inS]; dd = d[inS]
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    adm = (np.abs(dd[:, None] - dd[None]) <= 2 * h) & ~np.eye(len(inS), dtype=bool)
    JF = (D - 2 * np.sin(th0 / 2) * dd[:, None])[adm].min() - h
    Jfree = D[adm].min() - h
    sel = np.argsort(tm)[:12]
    Cv = coef[sel] @ coef[sel].T; sd = np.sqrt(np.diag(Cv)); R = Cv / np.outer(sd, sd)
    pno = multivariate_normal(mean=np.zeros(len(sel)), cov=R + 1e-12 * np.eye(len(sel)), allow_singular=True).cdf(tm[sel])
    pq = chi2.sf(h ** 2 / var[np.array(ks)[sel]], 3).sum()
    # E_h already contains G (|eta|<=h on S) and the hq event; failure total:
    Pjump = 1 - pno - pq - dh - dF
    return dict(h=h, nband=len(band), PLUB=PLUB, Bfix=Bfix, JF=JF, Jfree=Jfree, th0=th0, Pjump=Pjump)


if __name__ == "__main__":
    out = {}
    for rho0 in [float(x) for x in sys.argv[1:]] or [0.02, 0.05, 0.1, 0.2]:
        with ProcessPoolExecutor(11) as ex:
            R = list(ex.map(site, [(c, rho0, 0.02, 0.02) for c in sites], chunksize=4))
        A = lambda k: np.array([x[k] for x in R], dtype=float)
        Qs = lambda a: f"5%={np.nanpercentile(a,5):.3f} med={np.nanmedian(a):.3f} 95%={np.nanpercentile(a,95):.3f} min={np.nanmin(a):.3f} max={np.nanmax(a):.3f}"
        print(f"=== rho0={rho0}", flush=True)
        for k in ["h", "nband", "Bfix", "PLUB", "th0", "Jfree", "JF", "Pjump"]:
            print(f"  {k:6s}", Qs(A(k)), flush=True)
        ok = A("JF") > A("PLUB"); okf = A("Jfree") > A("PLUB")
        print(f"  frac band<=NMAX {np.mean(~np.isnan(A('PLUB'))):.3f}  frac JF>PLUB {np.mean(ok):.3f}  frac Jfree>PLUB {np.mean(okf):.3f}  "
              f"Pjump on ok sites med {np.nanmedian(np.where(ok, A('Pjump'), np.nan)) if ok.any() else float('nan'):.3f}", flush=True)
        out[rho0] = R
    np.save(pathlib.Path(__file__).with_name("scan_rho.npy"), out, allow_pickle=True)
