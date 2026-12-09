import sys, numpy as np, gudhi
sys.stdout.reconfigure(encoding="utf-8")
rng=np.random.default_rng(0); n=100; s=float(sys.argv[1]) if len(sys.argv)>1 else 0.36; N=1000
def M(X):
    st=gudhi.AlphaComplex(points=X).create_simplex_tree(); st.compute_persistence(homology_coeff_field=2)
    d=st.persistence_intervals_in_dimension(1)
    if len(d)==0: return 0.0
    d=np.sqrt(d); return 0.5*(d[:,1]-d[:,0]).max()
th=rng.uniform(0,2*np.pi,(N,n)); C=[M(np.c_[np.cos(t),np.sin(t),np.zeros(n)]) for t in th]
Q=[M(rng.uniform(-1.1,1.1,(n,3))) for _ in range(N)]
C=np.array(C); Q=np.array(Q)
ec=(C<=s).mean(); eq=(Q>s).mean()
print("circle M min/median", C.min(), np.median(C), "err", ec)
print("cube M max/median", Q.max(), np.median(Q), "err", eq)
print("empirical R", 0.5*ec+0.5*eq)
