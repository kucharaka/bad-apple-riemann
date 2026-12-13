"""Recompute the first 512 positive zeta ordinates offline, using only NumPy.

Numerical cross-checks, not an interval proof. See https://dlmf.nist.gov/25.10
for Hardy's Z and https://dlmf.nist.gov/25.11#iii for Euler-Maclaurin.
"""
from decimal import Decimal
from functools import lru_cache
from fractions import Fraction
from math import comb, factorial
from pathlib import Path
import numpy as np


def coefficients(m):
    # Bernoulli B_2k / (2k)! computed over Q, then rounded to float.
    b = [Fraction(1)]
    for n in range(1, 2*m+1):
        b.append(-sum(comb(n+1, k)*v for k, v in enumerate(b))/(n+1))
    return [float(b[k] / factorial(k)) for k in range(2, 2*m+1, 2)]


C = coefficients(30)


@lru_cache(None)
def log_table(n):
    exact = [Decimal(k).ln() for k in range(1, n+1)]
    logn = np.array(exact, dtype=float)
    low = np.array([float(v - Decimal.from_float(float(h))) for v,h in zip(exact, logn)])
    return logn, low


def split(x):
    # Dekker split for accurate products of angles t*log(k).
    a = (2**27+1)*x
    h = a - (a-x)
    return h, x-h


def zeta(s, n=352, refine=False):
    s = np.atleast_1d(s).astype(np.complex128)
    logn, low = log_table(n)
    t = s.imag[:, None]
    angle = t * logn
    terms = np.exp(-s.real[:, None]*logn - 1j*angle)
    if refine:
        th, tl = split(t)
        lh, ll = split(logn)
        error = (((th*lh-angle)+th*ll)+tl*lh)+tl*ll + t*low
        terms *= 1 - 1j*error
    # Euler-Maclaurin tail starting with k=n, after the sum to n-1.
    tail = n/(s-1) + 0.5
    p = s/n
    for k,c in enumerate(C, 1):
        tail += c*p
        p *= (s+2*k-1)*(s+2*k)/(n*n)
    return terms[:, :-1].sum(axis=1) + terms[:, -1]*tail


def theta(t):
    # Continuous Stirling phase; only evaluated at t >= 10.
    z = 0.25 + 0.5j*t
    lg = (z-0.5)*np.log(z)-z
    for k,c in enumerate(C[:12],1):
        lg += (c*factorial(2*k-2))/z**(2*k-1)
    return lg.imag - (0.5*np.log(np.pi))*t


def hardy(t, **options):
    return (np.exp(1j*theta(t))*zeta(0.5+1j*t, **options)).real


def count_at(height, steps):
    # Riemann-von Mangoldt: continue arg(zeta) from sigma=2 horizontally.
    # Re zeta(2+it)>0, hence there is no winding on the right vertical.
    values = zeta(np.linspace(2, 0.5, steps)+1j*height)
    a = np.unwrap(np.angle(values))
    assert np.abs(np.diff(a)).max() < 0.1
    count = 1 + (theta(height)+a[-1])/np.pi
    assert abs(count - round(count)) < 1e-8
    return round(count)


def main():
    grid = np.arange(10, 851, 1/16)
    values = np.concatenate([hardy(g) for g in np.array_split(grid, 20)])
    idx = np.nonzero(np.diff(np.signbit(values)))[0]
    assert len(idx) > 512
    # Check all crossings, including a few spare ones above the target.
    assert len(idx) == count_at(grid[-1], 257)
    a,b = grid[idx], grid[idx+1]
    neg = np.signbit(values[idx])
    for _ in range(14):
        mid = (a+b)/2
        left = np.signbit(hardy(mid)) == neg
        a,b = np.where(left, mid, a), np.where(left, b, mid)
    va,vb = hardy(a,refine=True), hardy(b,refine=True)
    slope = (vb-va)/(b-a)
    roots = a - va/slope
    roots -= hardy(roots,refine=True)/slope
    # Different cutoff for a second evaluation of every complex residual.
    residual = abs(zeta(0.5+1j*roots, n=503, refine=True))
    assert np.all((a < roots) & (roots < b))
    assert max(residual) < 1e-10
    assert max(residual/abs(slope)) < 1e-11
    stop = (roots[511]+roots[512])/2
    assert count_at(stop, 129) == count_at(stop, 1025) == 512
    out = Path(__file__).with_name('zeros.txt')
    np.savetxt(out, roots[:512], fmt='%.14f')
    read = np.loadtxt(out)
    assert len(read) == 512 and np.all(np.diff(read) > 0)
    print(f'N({stop:.9f}) = 512, first {read[0]:.14f}, last {read[-1]:.14f}')
    print(f'min gap {min(np.diff(read)):.9f}, max |zeta| {max(residual):.3g}, '
          f'max estimated ordinate error {max(residual/abs(slope)):.3g}')


if __name__ == '__main__':
    main()
