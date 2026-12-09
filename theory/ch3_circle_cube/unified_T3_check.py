# 통합 셋째 항의 핵심 부등식을 구간 산술로 엄밀 검사한다.
#   m = ceil(1.85/s),  a = u s  (0 <= u <= gamma/4, 즉 n >= 64),  gamma = (4/5) kappa^{-1/3}
#   주장:  r'(s,a) - a  >=  s A(s) / kappa^{1/3},   A(s) = min(1, 0.7 + 0.8 s),   0 < s < 1/2
# 그러면  n kappa r'^3 >= s^3 (A(s) n^{1/3} + 4/5)^3  (kappa^{1/3} a = (4/5) s n^{-1/3}).
import sys; sys.stdout.reconfigure(encoding="utf-8")
from mpmath import mp, iv, mpf
mp.dps=30; iv.dps=30
V=iv.mpf('2.2')**3; kap=4*iv.pi/(3*V); k3=kap**(iv.mpf(1)/3); r3=iv.sqrt(3); K0=r3/(1+r3)
gam=iv.mpf('0.8')/k3; umax=gam/4
def G(S,U,m):
    a=U*S; D=2*iv.sqrt(S*(S+a)); c=iv.mpf('1.1')-D/r3
    r=a+2*S-r3*c/m; h=a+2*S-D/r3-(1+r3)*c/m
    A=iv.mpf('0.7')+iv.mpf('0.8')*S
    A=iv.mpf([min(mpf(1),A.a),min(mpf(1),A.b)])
    need=S*A/k3
    # r' = r - K0*max(h,0)
    hp=iv.mpf([max(mpf(0),h.a),max(mpf(0),h.b)])
    return r-K0*hp-a-need, c
def check(slo,shi,m,depth=0):
    S=iv.mpf([slo,shi]); stack=[(S,iv.mpf([0,umax.b]))]; boxes=0
    while stack:
        S,U=stack.pop(); boxes+=1
        g,c=G(S,U,m)
        assert c.a>0
        if g.a>0: continue
        if S.delta<mpf('1e-7'): return False,(S,U,g)
        sm=S.mid; um=U.mid
        if S.delta/ (shi-slo) >= U.delta/umax.b:
            stack+=[(iv.mpf([S.a,sm]),U),(iv.mpf([sm,S.b]),U)]
        else:
            stack+=[(S,iv.mpf([U.a,um])),(S,iv.mpf([um,U.b]))]
    return True,boxes
# (1) s <= s_* (m>=11 영역): h<=0 이고 해석적 부등식. 여기서도 구간 검사로 확인: s in (0.002, 1.85/10]
ok_all=True
for m in range(4,31):
    slo=mpf('1.85')/m; shi=mpf('1.85')/(m-1) if m>1 else mpf('0.5')
    shi=min(shi,mpf('0.5')); 
    if slo>=shi: continue
    ok,info=check(slo,shi,m); print("m",m,"s in [",mp.nstr(slo,5),",",mp.nstr(shi,5),"]", "OK boxes" if ok else "FAIL", info if ok else info)
    ok_all&=ok
print("interval check m=4..30 (s >= 1.85/30 = 0.0617):",ok_all)
# (2) 해석적 부분 (s <= 0.0754, 임의의 m = ceil(1.85/s)) 의 상수 확인
from mpmath import sqrt as msqrt, pi as mpi, cbrt as mcbrt
kapm=4*mpi/(3*mpf('2.2')**3); k3m=mcbrt(kapm); g4=mpf('0.8')/k3m/4; K0m=msqrt(3)/(1+msqrt(3))
c1=2-mpf('1.1')*msqrt(3)/mpf('1.85'); c2=2/mpf('1.85')          # r-a >= s(c1 + c2 s)
w=2*msqrt(1+g4)/msqrt(3)-g4                                        # w'-a >= w s
print("r-a >= s(%s + %s s);  w'-a >= %s s" % (mp.nstr(c1,8),mp.nstr(c2,8),mp.nstr(w,8)))
L0=(1-K0m)*c1+K0m*w; L1=(1-K0m)*c2; inv=1/k3m
print("case h>0: r'-a >= s(%s + %s s); need s*%s*(0.7+0.8 s)" % (mp.nstr(L0,8),mp.nstr(L1,8),mp.nstr(inv,8)))
sstar=(L0-inv*mpf('0.7'))/(inv*mpf('0.8')-L1); print("case h>0 analytic valid for s <=",mp.nstr(sstar,6))
print("case h<=0 analytic margin at s=0:",mp.nstr(c1-inv*mpf('0.7'),6)," slope margin:",mp.nstr(c2-inv*mpf('0.8'),6))
