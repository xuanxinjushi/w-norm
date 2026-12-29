"""Independent finite-dimensional checks for The W-Norm preprint.
Only numerical corroboration; proofs are provided in the manuscript.
"""
import math
import numpy as np


def w_norm(x, q, k):
    if not (0 <= q < 1 and k >= 0):
        raise ValueError("require 0 <= q < 1 and k >= 0")
    a = np.abs(np.asarray(x, dtype=float))
    m, cross = 0., 0.
    for z in a:
        cross += z * m
        m = max(z, q*m)
    return math.sqrt(float(a @ a) + 2*k*cross)


def lambda_sharp(q):
    return 2 if q <= 1/math.sqrt(2) else 1/(q*math.sqrt(1-q*q))


def c_sharp(q):
    return 1 if q <= 1/math.sqrt(2) else q/math.sqrt(1-q*q)


def sharp_sequence(q,K,L):
    s = math.sqrt(1-q*q)
    r = s/q
    return np.array([r**(K-j) for j in range(K+1)] + [s*q**j for j in range(1,L+1)])


def ratio(x,q):
    a=np.abs(np.array(x,float)); m=0; cross=0
    for z in a:
        cross+=z*m; m=max(z,q*m)
    return 2*cross/(a@a)


def interaction(F, periods, amplitudes):
    out=0
    n=len(periods)
    for mask in range(1<<n):
        x=np.zeros(max(periods)+1)
        for i in range(n):
            if mask>>i &1: x[periods[i]]=amplitudes[i]
        out += (-1)**(n-mask.bit_count()) * F(x)
    return out


def test():
    rgen=np.random.default_rng(8404)
    results=[]
    for q in (0, .2, .5, 1/math.sqrt(2), .75,.8,.9,.95,.99):
        lam=lambda_sharp(q); c=c_sharp(q); kap=1/lam
        for a,b in np.exp(rgen.uniform(-6,6,(10000,2))):
            slack=lam*a*a+c*(b*b-max(a,q*b)**2)-2*a*b
            assert slack >= -1e-10*max(a*a,b*b,1)
        for d in (2,3,7,30,360):
            for _ in range(125):
                x=rgen.normal(size=d);y=rgen.normal(size=d)
                nx=w_norm(x,q,kap);ny=w_norm(y,q,kap)
                assert w_norm(x+y,q,kap) <= nx+ny+1e-10
                assert np.isclose(w_norm(-1.8*x,q,kap),1.8*nx,rtol=1e-12)
                assert nx >= np.linalg.norm(x)-1e-10
                assert nx <= math.sqrt(1+kap*lam)*np.linalg.norm(x)+1e-10
        if q>1/math.sqrt(2):
            a=sharp_sequence(q,50,50)
            deficit=(lam-c)*(math.sqrt(1-q*q)/q)**100+c*q**100
            assert abs((lam-ratio(a,q))*(a@a)-deficit)<2e-10
        results.append((q,kap))
    q=.8;k=.4
    first=w_norm([1,2,3],q,k)**2
    second=w_norm([3,2,1],q,k)**2
    assert np.isclose(first,20.4)
    assert np.isclose(second,20.72)
    for r in (2,3,4,5):
        inds=list(range(r)); amps=list(np.arange(1,r+1,dtype=float));q=.8;k=.4
        lhs=interaction(lambda x:w_norm(x,q,k)**2,inds,amps)
        rhs=2*k*(-1)**r*amps[-1]*min(q**(inds[-1]-1-inds[j])*amps[j] for j in range(r-1))
        assert np.isclose(lhs,rhs,atol=2e-12), (r,lhs,rhs)
    print('Sharp Bellman inequality: 90,000 positive input checks PASS')
    print('Norm axioms + Euclidean bound at sharp endpoint: 5,625 randomized pairs PASS')
    print('Sharpness extremizer identity: PASS')
    print('Permutation example N^2 = 20.40 vs 20.72: PASS')
    print('Möbius interactions orders 2 through 5: PASS')
    print('q    kappa_limit')
    for q,k in results: print(f'{q:6.4f} {k:12.8f}')

if __name__=='__main__': test()
