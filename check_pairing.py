"""The pairing half of the stability theorem at 60 digits (mpmath), on perturbed regular polygons small enough
that E < 1/(1 + 2m^2). Sanity test only: delta is the oscillation on 4001 equally spaced angles, a lower bound
for the true oscillation, which makes S and E smaller and the asserted inequalities harder to satisfy."""
from math import comb
import random
import mpmath as mp

mp.mp.dps = 60
random.seed(5)


def coeff(m, k, r, R, H):
    A = R * R + H
    return sum(comb(m, j) * comb(m - j, j + k) * (R * r) ** (2 * j + k) * (A + r * r) ** (m - k - 2 * j)
               for j in range((m - k) // 2 + 1))


for n, eps in ((3, mp.mpf('1e-14')), (5, mp.mpf('1e-16')), (7, mp.mpf('1e-18')), (9, mp.mpf('1e-20'))):
    m = n - 1
    R, H, b0 = mp.mpf('1.3'), mp.mpf('0.4'), mp.mpf('0.9')
    pts = [b0 * (1 + eps * random.gauss(0, 1)) * mp.expj(2 * mp.pi * j / n + eps * random.gauss(0, 1))
             for j in range(n)]
    P = [sum((H + abs(R * mp.expj(2 * mp.pi * t / 4001) - s) ** 2) ** m for s in pts) for t in range(4001)]
    delta = max(P) - min(P)
    r = [abs(s) for s in pts]
    b = max(r)
    c0 = min(mp.mpf(1) / 128, 1 - coeff(m, 0, mp.mpf(0), R, H) / coeff(m, 0, b, R, H))
    S = delta / c0 * sum((1 - mp.mpf(k) / n) / coeff(m, k, b, R, H) for k in range(1, n))
    E = max(delta / (2 * coeff(m, k, b, R, H)) + (2 * m - k) * S for k in range(1, n))
    spread = sum(1 - x / b for x in r)
    assert spread <= S and E < mp.mpf(1) / (1 + 2 * m * m), (n, E)
    # best rotation of the regular n-gon of radius b, then nearest-vertex assignment must be a bijection
    best = None
    for t in range(2001):
        shift = 2 * mp.pi / n * t / 2000
        verts = [b * mp.expj(shift + 2 * mp.pi * l / n) for l in range(n)]
        idx = [min(range(n), key=lambda l: abs(s - verts[l])) for s in pts]
        if len(set(idx)) == n:
            d = max(abs(s - verts[l]) for s, l in zip(pts, idx))
            best = d if best is None or d < best else best
    bound = b * (S + 2 * m * E / n)
    assert best is not None and best <= bound
    print(f"n = {n}: delta = {mp.nstr(delta, 3)}, spread {mp.nstr(spread, 3)} <= S = {mp.nstr(S, 3)}, "
          f"E = {mp.nstr(E, 3)} < 1/(1+2m^2) = {mp.nstr(mp.mpf(1)/(1+2*m*m), 3)}, "
          f"max point-vertex distance {mp.nstr(best, 3)} <= {mp.nstr(bound, 3)}")
print("pairing checks passed")
