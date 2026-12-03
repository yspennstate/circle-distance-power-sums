"""Exact checks of the reduction from the points to the three-variable inequality, independent of the two
certificate programs.

1. The Laurent coefficients A_k(r) of (A + r^2 + R r (w + 1/w))^m, obtained by repeated multiplication, agree
   with the closed form.
2. For random rational data with 0 < a < b and ab > A, the test function W_b(a, theta), computed from the
   multiplied coefficients, equals 1 + x^m sum_k C_k g_k(eta, z) with g_k the weighted mean of eta^(m-k-2j).
3. The identity of Section 5 of the paper:
   eta^(-m)(1 + eta^m L) = F_n + (1 - eta)[sum eta^-j - sum C_k D_k].
4. A centred regular n-gon gives a constant potential (all modes 1..m cancel), at random radius, R and H.
5. The explicit failure of the single-site test at n = 19 (R = 1, H = 0, b = 1000, a = 999).
6. The derivative -2m + csc^2(pi/n) of the large-radius limit, by finite differences, and its sign change
   between n = 18 and n = 19.
All arithmetic in steps 1-5 is exact (fractions); cos(k theta) is generated from a rational cos(theta) by the
Chebyshev recurrence.
"""
from fractions import Fraction as Q
from math import comb, sin, pi
import random

random.seed(20261203)


def laurent(m, A, Rr):
    """Coefficients of (A + Rr (w + 1/w))^m by repeated multiplication; dict degree -> value."""
    poly = {0: Q(1)}
    for _ in range(m):
        new = {}
        for d, v in poly.items():
            for off, c in ((-1, Rr), (0, A), (1, Rr)):
                new[d + off] = new.get(d + off, 0) + v * c
        poly = new
    return poly


def closed_A(m, k, r, R, H):
    A = R * R + H
    return sum(comb(m, j) * comb(m - j, j + k) * (R * r) ** (2 * j + k) * (A + r * r) ** (m - k - 2 * j)
               for j in range((m - k) // 2 + 1))


def cheb(c, n):
    t = [Q(1), c]
    for _ in range(2, n + 1):
        t.append(2 * c * t[-1] - t[-2])
    return t


def rand_q(lo, hi, den=997):
    return lo + (hi - lo) * Q(random.randint(1, den - 1), den)


checks = 0
# 1-3
for n in range(2, 19):
    m = n - 1
    for _ in range(6):
        R = rand_q(Q(1, 3), Q(3))
        H = rand_q(Q(0), Q(2)) if random.random() < 0.7 else Q(0)
        A = R * R + H
        b = rand_q(Q(1, 2), Q(6))
        # choose a with ab > A and a < b when possible, else any a < b
        lo = A / b
        a = rand_q(lo, b) if lo < b else rand_q(Q(0), b)
        c = rand_q(Q(-1), Q(1))
        T = cheb(c, n)
        Pa, Pb = laurent(m, A + a * a, R * a), laurent(m, A + b * b, R * b)
        for k in range(0, m + 1):
            assert Pa[k] == Pa[-k] == closed_A(m, k, a, R, H)
            assert Pb[k] == closed_A(m, k, b, R, H)
        Ck = [None] + [Q(2 * (n - k), n) * T[k] for k in range(1, n)]
        W = 1 + sum(Ck[k] * Pa[k] / Pb[k] for k in range(1, n))
        if a * b > A:
            sa, sb = (A + a * a) / (R * a), (A + b * b) / (R * b)
            eta, z, x = sa / sb, 1 / (sb * sb), a / b
            assert 0 < x < eta < 1 and sa >= 2 and 0 < z <= Q(1, 4)
            g, D = [None], [None]
            for k in range(1, n):
                p = [comb(m, j) * comb(m - j, j + k) * z ** j for j in range((m - k) // 2 + 1)]
                g.append(sum(pj * eta ** (m - k - 2 * j) for j, pj in enumerate(p)) / sum(p))
                D.append(sum(pj * sum(eta ** i for i in range(m - k - 2 * j)) for j, pj in enumerate(p)) / sum(p))
                assert D[k] == (1 - g[k]) / (1 - eta)
            L = sum(Ck[k] * g[k] for k in range(1, n))
            assert W == 1 + x ** m * L
            Fn = 1 + sum(Ck[k] for k in range(1, n))
            lhs = (1 + eta ** m * L) / eta ** m
            rhs = Fn + (1 - eta) * (sum(eta ** (-j) for j in range(1, m + 1)) - sum(Ck[k] * D[k] for k in range(1, n)))
            assert lhs == rhs
        checks += 1
print(f"reduction identities (coefficients, W = 1 + x^m L, the Section 5 identity): {checks} exact random cases, "
      f"n = 2..18")

# 4. A centred regular polygon gives a constant potential. To stay in exact rational arithmetic we use the two
# polygons with rational vertex coordinates, the antipodal pair and the square, and evaluate the potential at
# nine rational points (R(1 - t^2)/(1 + t^2), 2Rt/(1 + t^2)) of the circle.
for (n, verts) in ((2, [(1, 0), (-1, 0)]), (4, [(1, 0), (0, 1), (-1, 0), (0, -1)])):
    m = n - 1
    for _ in range(5):
        R, H, r = rand_q(Q(1, 3), Q(3)), rand_q(Q(0), Q(2)), rand_q(Q(1, 5), Q(4))
        vals = set()
        for _ in range(9):
            t = rand_q(Q(-3), Q(3))
            px, py = R * (1 - t * t) / (1 + t * t), R * 2 * t / (1 + t * t)
            vals.add(sum((H + (px - r * vx) ** 2 + (py - r * vy) ** 2) ** m for vx, vy in verts))
        assert len(vals) == 1
print("regular 2-gon and square: potential exactly constant at 9 rational points of the circle (5 cases each)")

# 5. explicit failure at n = 19
n, m = 19, 18
c = Q(945817, 10 ** 6)
T = cheb(c, n)
Pa, Pb = laurent(m, Q(1 + 999 ** 2), Q(999)), laurent(m, Q(1 + 1000 ** 2), Q(1000))
W = 1 + sum(Q(2 * (n - k), n) * T[k] * Pa[k] / Pb[k] for k in range(1, n))
assert Q(-415742, 10 ** 9) < W < Q(-415740, 10 ** 9)
print(f"n = 19, R = 1, H = 0, b = 1000, a = 999, cos theta = 0.945817: W = {float(W):.9f} (exact, negative)")

# 6. derivative of the limit test L(x) = 1 + sum C_k x^(2m-k) at theta = 2 pi / n, x = 1
from math import cos
for n in (17, 18, 19, 20, 30):
    m = n - 1
    th = 2 * pi / n
    C = [2 * (1 - k / n) * cos(k * th) for k in range(1, n)]
    Lx = lambda x: 1 + sum(Ck * x ** (2 * m - k) for k, Ck in zip(range(1, n), C))
    h = 1e-6
    fd = (Lx(1 + h) - Lx(1 - h)) / (2 * h)
    pred = -2 * m + 1 / sin(pi / n) ** 2
    assert abs(Lx(1)) < 1e-9 and abs(fd - pred) < 1e-4, (n, fd, pred)
    print(f"  n = {n}: L(1) = {Lx(1):+.1e}, dL/dx(1) = {fd:+.6f}, -2m + csc^2(pi/n) = {pred:+.6f}")
print("all checks passed")
