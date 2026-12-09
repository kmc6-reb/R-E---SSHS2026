"""Coordinates cannot determine the pore ring (information argument) + empirical linear readout.
For each ring-certified site (Prop 1*/2): X = 18 A window, X' = {c} u 37 nearest (exactly the points F depends on;
frame residues c+-1 are among them). F(X') = F(X). If the angular projection of U_alpha(X') misses some angle,
then every loop in U_alpha(X') has winding 0 around l, while X has a winding +-1 loop at alpha_c(X).
We report alpha_gap(X') = sup{alpha : projection of U_alpha(X') not full} (bisection, conservative grid)."""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tetramer_check import structure, axis_dist, q, RAD, D
from tetramer_cert2 import certify, angles, GRID
from tetramer_robust import cert_h

K = 37


def full_cover(X, w, alpha, S):
    ang, rho = angles(X, S); R = np.sqrt(np.maximum(alpha + w, 0))
    if np.any(R >= rho):
        return True
    half = np.arcsin(R / rho); cov = np.zeros(len(GRID), bool)
    for a0, h in zip(ang, half):
        cov |= np.abs(np.angle(np.exp(1j * (GRID - a0)))) <= h + 2 * np.pi / len(GRID)
    return cov.all()


def alpha_gap(X, w, S, lo, hi, it=30):
    if full_cover(X, w, lo, S):
        return lo
    if not full_cover(X, w, hi, S):
        return hi
    for _ in range(it):
        m = (lo + hi) / 2
        if full_cover(X, w, m, S):
            hi = m
        else:
            lo = m
    return lo


if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from channel_ml.coord_feat import coord_table
    for name in ["KCNH2", "Kir2.1"]:
        S = structure(name); xyz, w = S["xyz"], S["w"]
        rows = []; feats = []; labs = []; poss = []
        ct = coord_table(xyz, S["ci_of"], sorted(S["ci_of"]))
        for c in sorted(S["ci_of"]):
            ci = S["ci_of"][c]; d = np.linalg.norm(xyz - xyz[ci], axis=1)
            Pc = np.where(d <= RAD)[0]; chains = [Pc[S["copy"][Pc] == cp] for cp in S["copies"]]
            lb = cert_h(chains, Pc, S, 0.0); cert = lb is not None
            if cert:
                cc = certify(chains, S); o = np.argsort(d); o = o[o != ci][:K]; Xp = np.r_[ci, o]
                a_ax = (axis_dist(xyz[Pc], S) ** 2 - w[Pc]).min()
                ag = alpha_gap(xyz[Xp], w[Xp], S, -20.0, 60.0)
                rows.append((c, cc["a_c"], a_ax, ag, len(set(S["copy"][o]))))
            f = ct[c].ravel(); feats.append(np.nan_to_num(f)); labs.append(int(cert)); poss.append(c)
        R = np.array(rows)
        print(f"== {name}: certified sites {len(R)}")
        print(f"   alpha_c(X) (ring level)       : med {np.median(R[:,1]):.2f}  t={q(np.median(R[:,1])):.2f}")
        print(f"   alpha_gap(X') (37-NN no-wind) : med {np.median(R[:,3]):.2f}  t={q(np.median(R[:,3])):.2f}, min {R[:,3].min():.2f}")
        print(f"   sites with alpha_gap(X') > alpha_c(X): {(R[:,3] > R[:,1]).sum()} / {len(R)}   (F identical, ring at alpha_c only in X)")
        print(f"   sites with alpha_gap(X') >= alpha_ax(X): {(R[:,3] >= R[:,2]).sum()} / {len(R)}   (X' has no winding loop during whole ring lifetime)")
        print(f"   #chains among 37-NN: {sorted(set(R[:,4].astype(int)))}")
        # empirical linear readout of the certificate label from F (block CV by 20-residue blocks)
        Xf = np.array(feats); y = np.array(labs); P = np.array(poss); blk = P // 20; ub = np.unique(blk)
        rng = np.random.default_rng(0); folds = np.array_split(rng.permutation(ub), 5); sc = np.zeros(len(y))
        for fb in folds:
            te = np.isin(blk, fb); tr = ~te
            if y[tr].sum() == 0:
                continue
            m = LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced").fit(Xf[tr], y[tr]); sc[te] = m.decision_function(Xf[te])
        dax = axis_dist(xyz[[S['ci_of'][c] for c in P]], S)
        print(f"   linear readout of ring label from F: block-CV AUC {roc_auc_score(y, sc):.3f}; axis-distance alone AUC {roc_auc_score(y, -dax):.3f}")
