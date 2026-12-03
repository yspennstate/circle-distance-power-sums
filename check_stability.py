"""Floating-point checks (not part of any proof).

1. The positivity of the test in the regime ab <= R^2 + H (Proposition 4.5 of the paper): for random R, H, b
   and radii a < b with ab <= R^2 + H, at n = 19..40, W_b(a, theta) > 0 on a grid of angles.
2. The 1/128 margin of the three-variable inequality (Theorem 6.1), scanned on a grid at n = 6, 12, 18: the
   minimum of 1 + eta^m L - (1 - eta^m)/128 over (theta, eta, z) is nonnegative.
3. The stability theorem (Theorem 1.3) on perturbed regular polygons: delta, S and E computed from their
   definitions, then sum (1 - r_j/b) <= S, and, when E < 1/(1 + 2m^2), every point within b(S + 2mE/n) of a
   distinct vertex of the regular n-gon of radius b.
Needs numpy.
"""
import numpy as np
from math import comb

rng = np.random.default_rng(3)


def coeff(m, k, r, R, H):
    A = R * R + H
    return sum(comb(m, j) * comb(m - j, j + k) * (R * r) ** (2 * j + k) * (A + r * r) ** (m - k - 2 * j)
               for j in range((m - k) // 2 + 1))


def W(n, a, b, th, R, H):
    m = n - 1
    return 1 + sum(2 * (1 - k / n) * coeff(m, k, a, R, H) / coeff(m, k, b, R, H) * np.cos(k * th)
                   for k in range(1, n))


# 1
worst = np.inf
for n in range(19, 41):
    for _ in range(40):
        R, H = rng.uniform(0.3, 3), rng.uniform(0, 2) * (rng.random() < 0.7)
        A = R * R + H
        b = rng.uniform(0.2, 5)
        amax = min(b, A / b)
        for a in rng.uniform(0, amax, 5) * (1 - 1e-9):
            if a >= b:
                continue
            th = np.linspace(0, 2 * np.pi, 721)
            worst = min(worst, W(n, a, b, th, R, H).min())
print(f"regime ab <= A, n = 19..40, 4400 radii x 721 angles: min W = {worst:.3e} (must be > 0)")
assert worst > 0

# 2
for n in (6, 12, 18):
    m = n - 1
    th = np.linspace(0, np.pi, 1201)
    C = np.array([2 * (1 - k / n) * np.cos(k * th) for k in range(1, n)])
    mn = np.inf
    for eta in np.linspace(0, 1, 401)[1:-1]:
        for z in np.linspace(0, 0.25, 26):
            g = []
            for k in range(1, n):
                p = np.array([comb(m, j) * comb(m - j, j + k) * z ** j for j in range((m - k) // 2 + 1)])
                e = np.array([eta ** (m - k - 2 * j) for j in range((m - k) // 2 + 1)])
                g.append((p * e).sum() / p.sum())
            val = 1 + eta ** m * (np.array(g)[:, None] * C).sum(0) - (1 - eta ** m) / 128
            mn = min(mn, val.min())
    print(f"n = {n}: grid minimum of 1 + eta^m L - (1 - eta^m)/128 = {mn:.3e}")
    assert mn >= -1e-12

# 3
def potential(n, pts, R, H, phi):
    z = R * np.exp(1j * phi)
    return sum((H + np.abs(z - s) ** 2) ** (n - 1) for s in pts)

for n, eps in ((5, 1e-7), (7, 1e-8), (12, 1e-9), (5, 1e-3)):
    m = n - 1
    R, H, b0 = 1.3, 0.4, 0.9
    pts = b0 * np.exp(2j * np.pi * np.arange(n) / n)
    pts = pts * (1 + eps * rng.standard_normal(n)) * np.exp(1j * eps * rng.standard_normal(n))
    phi = np.linspace(0, 2 * np.pi, 200001)
    P = potential(n, pts, R, H, phi)
    delta = P.max() - P.min()
    r = np.abs(pts)
    b = r.max()
    A0b, A00 = coeff(m, 0, b, R, H), coeff(m, 0, 0.0, R, H)
    c0 = min(1 / 128, 1 - A00 / A0b)
    S = delta / c0 * sum((1 - k / n) / coeff(m, k, b, R, H) for k in range(1, n))
    E = max(delta / (2 * coeff(m, k, b, R, H)) + (2 * m - k) * S for k in range(1, n))
    spread = (1 - r / b).sum()
    line = f"n = {n:2d}, eps = {eps:.0e}: delta = {delta:.2e}, spread = {spread:.2e} <= S = {S:.2e}"
    assert spread <= S * (1 + 1e-6)
    if E < 1 / (1 + 2 * m * m):
        ang = np.angle(pts)
        best = np.inf
        for shift in np.linspace(0, 2 * np.pi / n, 4001):
            verts = b * np.exp(1j * (shift + 2 * np.pi * np.arange(n) / n))
            d = np.abs(pts[:, None] - verts[None, :])
            # each site to its nearest vertex; vertices must be distinct
            idx = d.argmin(1)
            if len(set(idx)) == n:
                best = min(best, d.min(1).max())
        bound = b * (S + 2 * m * E / n)
        line += f"; E = {E:.2e}, max distance to a matched vertex {best:.2e} <= {bound:.2e}"
        assert best <= bound
    else:
        line += f"; E = {E:.2e} too large for the pairing statement"
    print(line)
print("all sanity checks passed")
