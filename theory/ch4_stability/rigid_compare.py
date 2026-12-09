"""Route R1: rotation-about-c alignment + data-dependent PL bound, fixed membership.

Both F (frame features) and PL are invariant under rigid motions fixing c, so X' may be replaced by
X + r where r_i = eta_i + [v_i]x omega (omega = LS rotation fit of eta on the window), up to a second-order
rotation error |omega|^2 d / 2 which is added to h.
PL (fixed membership, psi = sqrt(alpha + W) scale shift <= h):
  B1 = max over bars of X of endpoint moduli omega(psi_e; h)  (or half t-length if psi-length <= 2h)
  B2 = (1/2) omega_g(2h)  (unmatched new bars of X')
F lower bound: |x_a - x_b| - h - 2 sin(theta0/2) d_a over near-equidistant pairs (|d_a-d_b|<=2h) in S.
"""
import sys, pathlib
import numpy as np
from scipy.stats import chi2
from concurrent.futures import ProcessPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src/experiments"))
from channel_ml.coord_feat import load_structure
from tda.gnm import GNMModel
from tda.residue_properties import residue_radius
import gudhi

K = 37; RAD = 18.0
xyz, aa, ci_of, _, _ = load_structure("KCNH2")
rr = np.array([residue_radius(a) for a in aa]); w2 = rr ** 2
gm = GNMModel(xyz, cutoff=7.5); T = gm._inv_sqrt_lambda_U
sites = [c for c in ci_of if c - 1 in ci_of and c + 1 in ci_of]


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def q(a):
    return np.sign(a) * np.sqrt(np.abs(a))


def site(args):
    c, rho0, dPL, dFr = args
    s = gm.scale_for_rmsd(rho0)
    ci = ci_of[c]; v = xyz - xyz[ci]; d = np.linalg.norm(v, axis=1)
    win = np.where((d <= RAD + 1.0))[0]                 # fit window (slightly larger)
    B = s * (T[win] - T[ci]); G = B @ B.T                # per-axis cov of eta on window
    n = len(win); V = v[win]
    M = sum(np.dot(x, x) * np.eye(3) - np.outer(x, x) for x in V)
    Minv = np.linalg.inv(M)
    # omega = Minv sum_j [v_j]x eta_j ; r_i = eta_i + [v_i]x omega
    S = np.hstack([skew(x) for x in V])                  # 3 x 3n  (acts on stacked eta)
    Om = Minv @ S
    A = np.eye(3 * n) + np.vstack([skew(x) @ Om for x in V])
    Ceta = np.kron(G, np.eye(3))                         # stacked (i,a) ordering
    Cr = A @ Ceta @ A.T
    Cw = Om @ Ceta @ Om.T
    lam = np.array([np.linalg.eigvalsh(Cr[3*i:3*i+3, 3*i:3*i+3]).max() for i in range(n)])
    # h: sum_i P(|r_i|>h) <= dPL - P(|omega| big)
    lw = np.linalg.eigvalsh(Cw).max(); wq = np.sqrt(lw * chi2.isf(0.01 * dPL, 3))
    hs = np.geomspace(1e-3, 3, 400)
    tail = np.array([chi2.sf(h * h / lam, 3).sum() for h in hs])
    h0 = hs[np.argmax(tail <= 0.99 * dPL)]
    h = h0 + 0.5 * wq * wq * (RAD + 1)                   # 2nd-order rotation error
    # translation-only h for reference
    lamT = np.einsum("ij,ij->i", B, B)
    tailT = np.array([chi2.sf(x * x / lamT, 3).sum() for x in hs]); hT = hs[np.argmax(tailT <= dPL)]
    # ---- PL bound on native window
    sel = np.where(d <= RAD)[0]; W = w2[sel].max(); r = np.sqrt(W)
    st = gudhi.AlphaComplex(points=xyz[sel], weights=w2[sel]).create_simplex_tree(); st.compute_persistence()
    g = lambda psi: q(psi * psi - W)
    B1 = 0.0
    for dim, (b, e) in st.persistence():
        if dim > 2 or np.isinf(e):
            continue
        pb, pe = np.sqrt(b + W), np.sqrt(e + W)
        om = lambda p: max(g(p + h) - g(p), g(p) - g(max(p - h, 0.0)))
        cost = max(om(pb), om(pe))
        if pe - pb <= 2 * h:
            cost = max(cost, 0.5 * (q(e) - q(b)))
        B1 = max(B1, cost)
    ps = np.linspace(0, 3 * r, 3000)
    B2 = 0.5 * max(g(p + 2 * h) - g(p) for p in ps)
    Bglob = h + 2 * np.sqrt(r * h)
    # ---- coordinate (frame) lower bound with residual
    o = np.argsort(d); o = o[o != ci]; top = o[:K]; dK = d[top[-1]]
    idx = {i: k for k, i in enumerate(win)}
    im, ip = ci_of[c - 1], ci_of[c + 1]
    Ri = lambda i: Cr[3*idx[i]:3*idx[i]+3, :]
    Cdu = (Ri(ip) - Ri(im))[:, [*range(3*idx[ip], 3*idx[ip]+3)]] if False else None
    Pu = np.zeros((3, 3 * n)); Pu[:, 3*idx[ip]:3*idx[ip]+3] = np.eye(3); Pu[:, 3*idx[im]:3*idx[im]+3] -= np.eye(3)
    Pw = np.zeros((3, 3 * n)); Pw[:, 3*idx[ip]:3*idx[ip]+3] = np.eye(3); Pw[:, 3*idx[im]:3*idx[im]+3] += np.eye(3)
    lu = np.linalg.eigvalsh(Pu @ Cr @ Pu.T).max(); lwv = np.linalg.eigvalsh(Pw @ Cr @ Pw.T).max()
    qq = chi2.isf(dFr / 2, 3); hu, hw = np.sqrt(qq * lu), np.sqrt(qq * lwv)
    u = xyz[ip] - xyz[im]; ww = v[im] + v[ip]; vp = ww - (ww @ u) / (u @ u) * u
    f1 = np.arcsin(min(1, hu / np.linalg.norm(u))); f2 = np.arcsin(min(1, (hw + np.linalg.norm(ww) * np.sin(f1)) / np.linalg.norm(vp)))
    cth = (np.cos(f1) + np.cos(f2) + np.cos(f1) * np.cos(f2) - 4 * np.sin(f1 / 2) ** 2 - 1) / 2
    th0 = np.arccos(np.clip(cth, -1, 1))
    inS = o[d[o] <= dK + 2 * h]; P = xyz[inS]; dd = d[inS]
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    adm = (np.abs(dd[:, None] - dd[None]) <= 2 * h) & ~np.eye(len(inS), dtype=bool)
    JF = (D - 2 * np.sin(th0 / 2) * dd[:, None])[adm].min() - h
    Jfree = D[adm].min() - h
    return dict(h=h, hT=hT, wq=wq, B1=B1, B2=B2, Bglob=Bglob, JF=JF, Jfree=Jfree, th0=th0)


if __name__ == "__main__":
    rho0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
    with ProcessPoolExecutor(11) as ex:
        R = list(ex.map(site, [(c, rho0, 0.05, 0.02) for c in sites], chunksize=8))
    Q = lambda k: (lambda a: f"5%={np.percentile(a,5):.3f} med={np.median(a):.3f} 95%={np.percentile(a,95):.3f} min={a.min():.3f} max={a.max():.3f}")(np.array([x[k] for x in R]))
    print("rho0", rho0, "sites", len(R))
    for k in ["hT", "h", "wq", "B1", "B2", "Bglob", "th0", "Jfree", "JF"]:
        print(f"{k:6s}", Q(k))
    A = np.array([x["JF"] for x in R]); Bm = np.array([max(x["B1"], x["B2"]) for x in R])
    print("frac JF > max(B1,B2):", np.mean(A > Bm), " frac Jfree > max(B1,B2):", np.mean(np.array([x['Jfree'] for x in R]) > Bm))
    np.save(pathlib.Path(__file__).with_name(f"rigid_{rho0}.npy"), R)
