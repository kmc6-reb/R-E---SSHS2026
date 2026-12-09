# 원주 쪽 검사: (i) 오분류는 반드시 최대 각도 간격 >= 2*arcsin(1-2s) 에서만 일어나는가(결정론적 함의), (ii) 간격 사건 확률 vs 상계
import sys, numpy as np, gudhi, math
sys.stdout.reconfigure(encoding="utf-8")
s=float(sys.argv[1]); n=100; N=int(sys.argv[2]); rng=np.random.default_rng(1)
thr=2*math.asin(1-2*s); q=math.asin(1-2*s)/math.pi
def M(X):
    st=gudhi.AlphaComplex(points=X).create_simplex_tree(); st.compute_persistence(homology_coeff_field=2)
    d=st.persistence_intervals_in_dimension(1)
    return 0.0 if len(d)==0 else 0.5*(np.sqrt(d[:,1])-np.sqrt(d[:,0])).max()
err=0; viol=0; gapev=0
for _ in range(N):
    t=np.sort(rng.uniform(0,2*np.pi,n)); g=np.diff(np.r_[t,t[0]+2*np.pi]).max()
    e=M(np.c_[np.cos(t),np.sin(t),np.zeros(n)])<=s; err+=e; gapev+=g>=thr; viol+=e and g<thr
print(f"s={s} N={N} err={err/N:.4f} gap_event={gapev/N:.4f} violations(err but small gap)={viol} bound n(1-q)^(n-1)={n*(1-q)**(n-1):.4f}")
G=rng.uniform(0,1,(200000,n)); G.sort(1); gaps=np.maximum(np.diff(G,axis=1).max(1),1-G[:,-1]+G[:,0])
print("large-sim P(maxgap>=q) =",(gaps>=q).mean())
