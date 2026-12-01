#!/usr/bin/env python3
"""Verification checks for finite weighted multibackbone combs. Run: python3 explore.py --all.

Finite-box computations use killed paths. In exact arithmetic the reported
return is a lower bound and adding escaped mass is an upper bound. Floating
point outputs are sanity checks, not interval arithmetic certificates.
No random-walk Monte Carlo or fitted exponents are used.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import json
import math
import time

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded
from scipy.special import gamma

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'checks'
CASES = {
    'standard_origin': {0: 1.0},
    'singleton_off_origin': {1: 1.0},
    'two_adjacent': {0: 1.0, 1: 1.0},
    'two_separated': {0: 1.0, 7: 1.0},
    'unequal_off_origin': {-3: 0.5, 4: 2.0},
    'three_unequal': {-2: 0.5, 0: 2.0, 3: 4.0},
    'weak_origin': {0: 0.01},
    'strong_origin': {0: 100.0},
}


def constant(a):
    return (1 + a.get(0, 0.0)) / math.sqrt(2 * sum(a.values())) / gamma(0.25)


def column(a, z, t):
    """Infinite-line inverse column by exact geometric tail elimination."""
    lo, hi = min(0, *a), max(0, *a)
    levels = np.arange(lo, hi + 1)
    s = math.sqrt((1 - z) * (1 + z))
    r = z / (1 + s)
    diag = 1 + t * np.array([a.get(int(j), 0.0) for j in levels])
    diag[0] -= z * r / 2
    diag[-1] -= z * r / 2
    ab = np.zeros((3, len(levels)))
    ab[1] = diag
    ab[0, 1:] = -z / 2
    ab[2, :-1] = -z / 2
    rhs = np.zeros(len(levels)); rhs[-lo] = 1
    g = solve_banded((1, 1), ab, rhs)
    return levels, g, s, r


def woodbury(a, z, t):
    """Different finite matrix formula, with no tail elimination."""
    s = math.sqrt((1 - z) * (1 + z)); r = z / (1 + s)
    b = np.array(list(a), dtype=int)
    v = r ** np.abs(b) / s
    R = r ** np.abs(b[:, None] - b[None, :]) / s
    if t == 0:
        return 1 / s
    W = R + np.diag([1 / (t * a[int(j)]) for j in b])
    return 1 / s - v @ np.linalg.solve(W, v)


def exact_walk(a, steps):
    """Full sparse rational transition iteration, with no truncation."""
    probs = {j: 1 / (2 * (1 + Fraction(v))) for j, v in a.items()}
    state = {(0, 0): Fraction(1)}
    ret = [Fraction(1)]
    for k in range(1, steps + 1):
        new = defaultdict(Fraction)
        for (x, y), mass in state.items():
            p = probs.get(y, Fraction(1, 2))
            new[x, y + 1] += p * mass
            new[x, y - 1] += p * mass
            if p != Fraction(1, 2):
                new[x + 1, y] += (Fraction(1, 2) - p) * mass
                new[x - 1, y] += (Fraction(1, 2) - p) * mass
        state = new
        assert sum(state.values()) == 1
        ret.append(state.get((0, 0), Fraction(0)))
    return ret


def killed_walk(a, steps, xcut, ycut, sample):
    """Direct 2D propagation; escaped path mass bounds all truncation error."""
    levels = np.arange(-ycut, ycut + 1)
    p = np.array([1 / (2 * (1 + a.get(int(j), 0.0))) for j in levels])
    b = [(j + ycut, 0.5 - p[j + ycut]) for j in a if abs(j) <= ycut]
    u = np.zeros((2 * ycut + 1, 2 * xcut + 1)); u[ycut, xcut] = 1
    v = np.empty_like(u)
    escaped = 0.0; ans = {}
    for k in range(1, steps + 1):
        escaped += p[0] * u[0].sum() + p[-1] * u[-1].sum()
        for row, h in b:
            escaped += h * (u[row, 0] + u[row, -1])
        v.fill(0)
        v[1:] = p[:-1, None] * u[:-1]
        v[:-1] += p[1:, None] * u[1:]
        for row, h in b:
            v[row, 1:] += h * u[row, :-1]
            v[row, :-1] += h * u[row, 1:]
        u, v = v, u
        if k in sample:
            ans[k] = {'return': float(u[ycut, xcut]), 'escaped': float(escaped),
                      'total_mass_error': float(abs(u.sum() + escaped - 1)),
                      'scaled_return': float(u[ycut, xcut] * (k / 2) ** 0.75),
                      'predicted_constant': float(constant(a)) if a else None}
    return ans


def singleton_coefficients(a, max_n=65536):
    """Cauchy coefficient extraction from closed form, independent of DP."""
    N = 8 * max_n
    radius = math.exp(-24 / N)
    w = radius * np.exp(2j * np.pi * np.arange(N) / N)
    s = np.sqrt(1 - w)
    H = (1 + a) / np.sqrt(2 * a * s + (1 + a * a) * s * s)
    c = np.fft.fft(H).real / N
    c[:max_n + 1] /= radius ** np.arange(max_n + 1)
    return c[:max_n + 1]


def gf(a, z):
    # Resolving the narrow theta~sqrt(s/A) peak explicitly aids quadrature.
    s = math.sqrt((1 - z) * (1 + z)); A = sum(a.values())
    width = min(0.25, math.sqrt(s / A))
    def f(theta):
        lev, g, _, _ = column(a, z, (1 - z) + 2 * z * math.sin(theta / 2) ** 2)
        return float(g[np.where(lev == 0)[0][0]])
    # Change variables theta=width*u near zero, then integrate the tail.
    v1, e1 = quad(lambda u: width * f(width * u), 0, 1, epsabs=1e-9)
    v2, e2 = quad(f, width, math.pi, epsabs=1e-8, epsrel=2e-10, limit=250)
    return (1 + a.get(0, 0.0)) * (v1 + v2) / math.pi


def check_resolvents():
    rng = np.random.default_rng(526)
    trials = []
    named = list(CASES.items())
    for k in range(35):
        B = sorted(rng.choice(np.arange(-12, 13), size=int(rng.integers(1, 7)), replace=False))
        named.append((f'random_{k}', {int(j): float(10 ** rng.uniform(-2, 2)) for j in B}))
    count = 0; max_diff_ratio = 0.; max_error_ratio = 0.; max_mass_error = 0.
    for name, a in named:
        A = sum(a.values()); M = sum(v * abs(j) for j, v in a.items())
        for z in [0.01, 0.2, 0.8, 0.99, 0.999999]:
            for t in [0., 1e-7, 0.01, 0.5, 2., 30.]:
                lev, g, s, r = column(a, z, t); g0 = g[-int(lev[0])]
                base = 1 / (s + A * t)
                tol = 3e-8 * max(1., g0, base)
                assert np.min(g) >= -tol
                assert g0 >= base - tol, (name, z, t, g0, base)
                assert g0 <= base + 3 * M / A + tol, (name, z, t)
                assert abs((s + A * t) * g0 - 1) <= 3 * M * t + tol * (s + A * t)
                for j, gj in zip(lev, g):
                    assert abs(gj - g0) <= 2 * abs(j) + tol
                    if j:
                        max_diff_ratio = max(max_diff_ratio, abs(gj - g0) / (2 * abs(j)))
                mass = g.sum() + (g[0] + g[-1]) * r / (1 - r)
                balance = (1 - z) * mass + t * sum(a[j] * g[j - lev[0]] for j in a)
                max_mass_error = max(max_mass_error, abs(balance - 1))
                assert abs(balance - 1) < 2e-8
                assert t * sum(a[j] * g[j - lev[0]] for j in a) <= 1 + 2e-8
                assert s * g0 <= 1 + 2e-8
                if M:
                    max_error_ratio = max(max_error_ratio, (g0 - base) / (3 * M / A))
                if z <= 0.99:
                    assert abs(g0 - woodbury(a, z, t)) < 2e-8 * max(1, g0)
                count += 1
        if name in CASES:
            rows = []
            for s_requested in [0.2, 0.02, 0.002, 0.0002]:
                z = math.sqrt(1 - s_requested * s_requested)
                s = math.sqrt((1-z)*(1+z)); actual = gf(a, z)
                lower = (1 + a.get(0, 0.)) / math.sqrt(2 * A * s + (1 + A * A) * s * s)
                upper = lower + 3 * (1 + a.get(0, 0.)) * M / A
                assert lower - 2e-6 <= actual <= upper + 2e-6
                rows.append({'s': s, 'G': actual, 'lower': lower, 'upper': upper,
                             'leading_ratio': actual * math.sqrt(2 * A * s) / (1 + a.get(0, 0.))})
            trials.append({'case': name, 'values': rows})
    # Scalar kernel bound used in the proof.
    for z in np.r_[np.geomspace(1e-8, 0.1, 50), np.linspace(0.1, 1 - 1e-12, 100)]:
        s = math.sqrt((1-z)*(1+z)); r = z / (1+s)
        assert (1-r)/s <= 1 + 1e-10
        assert abs((1-r)/s - 2/(1+z+s)) < 1e-10
    return {'pointwise_trials': count, 'max_spatial_bound_fraction': max_diff_ratio,
            'max_additive_bound_fraction': max_error_ratio,
            'max_mass_balance_error': max_mass_error, 'integrated_checks': trials}


def run_small():
    result = {}
    for name, a in CASES.items():
        exact_a = {j: Fraction(str(v)) for j, v in a.items()}
        ret = exact_walk(exact_a, 24)
        box = killed_walk(a, 24, 24, 24, set(range(2, 25, 2)))
        for k in range(1, len(ret), 2): assert ret[k] == 0
        assert all(ret[k+2] <= ret[k] for k in range(0, 23, 2))
        for k, vals in box.items():
            assert abs(vals['return'] - float(ret[k])) < 1e-13
            assert vals['escaped'] == 0
        result[name] = {'a': a, 'constant': float(constant(a)),
                        'exact_even_returns': {str(k): str(ret[k]) for k in range(0, 25, 2)}}
    # Independent exact edge case with no horizontal steps.
    ret = exact_walk({}, 24)
    for n in range(13):
        assert ret[2*n] == Fraction(math.comb(2*n, n), 4**n)
    assert result['standard_origin']['exact_even_returns']['2'] == '3/8'
    # The prefactor is not a function of A alone.
    assert abs(constant({0:1.}) / constant({1:1.}) - 2) < 1e-14
    return result


def run_singletons():
    result = {}
    for a in [0.01, 0.5, 1., 2., 4., 100.]:
        c = singleton_coefficients(a)
        small = exact_walk({0: Fraction(str(a))}, 24)
        for n in range(13): assert abs(c[n] - float(small[2*n])) < 2e-11
        assert np.all(c > 0)
        assert np.max(np.diff(c)) < 1e-10
        result[str(a)] = [{'n': n, 'return': float(c[n]),
                           'scaled': float(c[n] * n**0.75),
                           'ratio': float(c[n] * n**0.75 / constant({0:a}))}
                          for n in [16, 64, 256, 1024, 4096, 16384, 65536]]
    return result


def run_long(steps=1024):
    result = {}
    for name in ['standard_origin', 'singleton_off_origin', 'two_adjacent',
                 'two_separated', 'unequal_off_origin', 'three_unequal']:
        a = CASES[name]
        sample = {k for k in [64, 256, 1024, steps] if k <= steps}
        data = killed_walk(a, steps, 112, math.ceil(8*math.sqrt(steps))+max(map(abs,a)), sample)
        assert all(v['total_mass_error'] < 1e-11 for v in data.values())
        result[name] = data
        print(f'direct DP {name}: {data[steps]}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--steps', type=int, default=1024)
    args = parser.parse_args(); OUT.mkdir(exist_ok=True)
    report = {'seed':526, 'notes':'Floating point checks supplement proofs; no interval certification.',
              'gamma_quarter':float(gamma(.25)),
              'known_standard_constant':float(math.sqrt(2)/gamma(.25)),
              'survey_printed_constant':float(1/math.sqrt(2)/gamma(.25))}
    start=time.time()
    for name, func in [('small_exact',run_small), ('resolvent',check_resolvents),
                       ('singleton_coefficients',run_singletons)]:
        report[name]=func()
        (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(f'{name}: PASS ({time.time()-start:.1f}s)',flush=True)
    if args.all:
        report['long_direct']=run_long(args.steps)
        (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('ALL REQUESTED CHECKS PASSED',flush=True)

if __name__ == '__main__': main()
