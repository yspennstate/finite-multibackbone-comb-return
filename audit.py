#!/usr/bin/env python3
"""Second audit: no imports from explore.py and no reuse of its solver.

Use rational path propagation, high precision dense free-kernel perturbations,
and symbolic algebra to challenge the proof's most vulnerable normalizations.
"""
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import json
import math
import mpmath as mp
import sympy as sy

ROOT=Path(__file__).resolve().parent
mp.mp.dps=70

def paths(B, N):
    state={(0,0):F(1)}; ret=[F(1)]
    for _ in range(N):
        nxt=defaultdict(F)
        for (x,y),v in state.items():
            p=B.get(y,F(1,2))
            for dx,dy,w in [(0,1,p),(0,-1,p),(1,0,F(1,2)-p),(-1,0,F(1,2)-p)]:
                if w: nxt[x+dx,y+dy]+=v*w
        state=nxt
        ret.append(state.get((0,0),F(0)))
    return ret

def high_precision_inverse(a,z,t):
    s=mp.sqrt(1-z*z); r=z/(1+s)
    b=list(a); R=mp.matrix([[r**abs(i-j)/s for j in b] for i in b])
    v=mp.matrix([r**abs(i)/s for i in b])
    W=R+mp.diag([1/(t*a[j]) for j in b])
    alpha=mp.lu_solve(W,v)
    g0=1/s-(v.T*alpha)[0]
    return g0,s,r

report={}
# Independently enumerate paths for the one-comb closed form.
w=sy.Symbol('w'); a=sy.Symbol('a',positive=True)
for aval in [sy.Rational(1,100),sy.Rational(1,2),sy.Integer(1),sy.Integer(2),sy.Integer(100)]:
    H=(1+aval)/sy.sqrt(2*aval*sy.sqrt(1-w)+(1+aval**2)*(1-w))
    series=sy.series(H,w,0,7).removeO().expand()
    exact=paths({0:F(1,2*(1+F(aval)))},12)
    for n in range(7):
        assert sy.Rational(exact[2*n].numerator,exact[2*n].denominator)==series.coeff(w,n)
    assert all(exact[2*n+1]==0 for n in range(6))
report['symbolic_singleton_series']='5 strengths, coefficients through time 12, exact agreement'
# Exact reciprocal-strength symmetry and a specific failure of monotonicity.
s=sy.Symbol('s',positive=True)
Hsq=(1+a)**2/(2*a*s+(1+a*a)*s*s)
assert sy.simplify(Hsq-Hsq.subs(a,1/a))==0
p2=[paths({0:p},2)[2] for p in [F(1,3),F(1,4),F(1,6)]]
assert p2==[F(7,18),F(3,8),F(7,18)]
report['singleton_nonmonotonicity']=[str(x) for x in p2]
# Moving levels show why the theorem is pointwise in the environment.
for n in [1,2,5,12,20]:
    out=paths({2*n+1:F(1,4)},2*n)
    assert out[-1]==F(math.comb(2*n,n),4**n)
report['moving_backbone_counterexample']='n=1,2,5,12,20 checked exactly, b=2n+1'
# High precision, extreme scales and large separations, independent of tails.
scenarios=[{0:mp.mpf(1)}, {23:mp.mpf(1)},
           {-100:mp.mpf('1e-8'),17:mp.mpf('1e8')},
           {-50:mp.mpf('0.01'),0:mp.mpf('7'),80:mp.mpf('1.3')},
           {-1:mp.mpf('1e-6'),1:mp.mpf('1e-6')}]
count=0; maxfraction=mp.mpf(0)
for av in scenarios:
    A=sum(av.values()); M=sum(abs(j)*v for j,v in av.items())
    for sval in ['0.99','0.1','1e-5','1e-12','1e-20']:
        sz=mp.mpf(sval); z=mp.sqrt(1-sz*sz)
        for tval in ['1e-30','1e-12','0.001','2','1e8']:
            t=mp.mpf(tval)
            g,ss,r=high_precision_inverse(av,z,t)
            error=g-1/(ss+A*t)
            assert error>=-mp.mpf('1e-30'),(av,sval,tval,error)
            assert error<=3*M/A+mp.mpf('1e-30'),(av,sval,tval,error)
            if M: maxfraction=max(maxfraction,error/(3*M/A))
            if len(av)==1:
                b=next(iter(av)); aa=av[b]
                expected=(1-r**(2*abs(b)))/ss+r**(2*abs(b))/(ss+aa*t)
                assert abs(g-expected)<mp.mpf('1e-28')
            count+=1
report['extreme_high_precision_trials']=count
report['largest_additive_bound_fraction']=str(maxfraction)
# Tauberian normalization on exact binomial sequences with known GF.
for rho in [mp.mpf('0.25'),mp.mpf('0.5'),mp.mpf('0.75')]:
    n=mp.mpf(10)**8
    b=mp.exp(mp.loggamma(n+rho)-mp.loggamma(rho)-mp.loggamma(n+1))
    ratio=b*n**(1-rho)*mp.gamma(rho)
    assert abs(ratio-1)<mp.mpf('2e-9')
report['tauberian_gamma_normalization']='checked rho=1/4,1/2,3/4 at n=10^8'
(ROOT/'checks'/'independent_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
print('INDEPENDENT METHOD AUDIT PASSED')
