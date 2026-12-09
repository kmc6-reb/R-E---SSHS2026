"""Relative displacement scale vs pair distance (GNM, rho0)."""
import sys, pathlib, numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src/experiments"))
from channel_ml.coord_feat import load_structure
from tda.gnm import GNMModel
xyz, aa, ci_of, _, _ = load_structure("KCNH2")
gm = GNMModel(xyz, cutoff=7.5); T = gm._inv_sqrt_lambda_U
s = gm.scale_for_rmsd(float(sys.argv[1]) if len(sys.argv) > 1 else 0.2)
B = s * T; n = len(xyz)
rng = np.random.default_rng(0); I = rng.integers(0, n, 200000); J = rng.integers(0, n, 200000)
D = np.linalg.norm(xyz[I] - xyz[J], axis=1); tau = np.linalg.norm(B[I] - B[J], axis=1)
print("per-atom sd (per axis): med", np.median(np.linalg.norm(B, axis=1)))
for lo, hi in [(3, 4), (4, 6), (6, 8), (8, 12), (12, 18), (18, 36)]:
    m = (D >= lo) & (D < hi); print(f"dist {lo}-{hi}: n={m.sum()} tau med={np.median(tau[m]):.3f} 95%={np.percentile(tau[m],95):.3f} max={tau[m].max():.3f}")
# bonded i,i+1, i,i+2
ks = sorted(ci_of)
for k in (1, 2):
    p = [(ci_of[c], ci_of[c + k]) for c in ks if c + k in ci_of]
    t = np.array([np.linalg.norm(B[a] - B[b]) for a, b in p]); print(f"i,i+{k}: tau med={np.median(t):.3f} 95%={np.percentile(t,95):.3f}")
