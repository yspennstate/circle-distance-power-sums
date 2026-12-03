"""Rational interval certificate for the exterior Fejer inequality."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, isqrt

GRID = 1 << 20
SCALE = 1 << 34


def down(a):
    return a.numerator * SCALE // a.denominator


def up(a):
    return -down(-a)


def certify(n):
    m = n - 1

    @lru_cache(None)
    def angles(left, right):
        mid = Q(left + right, 2 * GRID)
        width = Q(right - left, 2 * GRID)
        far = max(abs(left), abs(right))
        # sin(theta) >= this rational lower bound on the interval.
        sine = Q(isqrt(GRID**2 - far**2), GRID)
        polys = [Q(1), mid]
        for _ in range(1, n):
            polys.append(2 * mid * polys[-1] - polys[-2])

        def bounds(k):
            slope = min(k*k, k/sine) if sine else k*k
            error = slope * width
            return max(-1, polys[k]-error), min(1, polys[k]+error)

        coeffs = []
        for k in range(1, n):
            lo, hi = bounds(k)
            weight = Q(2*(n-k), n)
            coeffs.append((down(lo*weight), up(hi*weight)))
        f = max(0, SCALE + sum(lo for lo, hi in coeffs))
        if left < GRID:
            _, upper = bounds(n)
            f = max(f, down((1-upper) / (n*(1-Q(left, GRID)))))
        return coeffs, f

    @lru_cache(None)
    def masses(k, z):
        # z = t * eta^2 in the proof. Here it ranges freely from 0 to 1/4.
        den = 4 * GRID
        count = (m-k)//2
        return tuple(comb(m, j)*comb(m-j, j+k)*z**j*den**(count-j)
                     for j in range(count+1))

    @lru_cache(None)
    def powers(h):
        # Scaled lower and upper bounds for S_i(h / GRID).
        low, high = [0], [0]
        for _ in range(m):
            low.append(SCALE + h*low[-1]//GRID)
            high.append(SCALE + (h*high[-1]+GRID-1)//GRID)
        return low, high

    @lru_cache(None)
    def moments(h, z):
        low, high = powers(h)
        ans = []
        for k in range(1, n):
            weights = masses(k, z)
            total = sum(weights)
            lo = sum(w*low[m-k-2*j] for j, w in enumerate(weights))
            hi = sum(w*high[m-k-2*j] for j, w in enumerate(weights))
            ans.append((lo//total, (hi+total-1)//total))
        return ans

    @lru_cache(None)
    def reciprocal_sum(h):
        return down(sum((Q(GRID, h)**j for j in range(1, m+1)), Q(0)))

    # Box coordinates for cos(theta), eta and 4z, each in units of 1/GRID.
    leaves = 0
    smallest_width = GRID
    stack = [(-GRID, GRID, 0, GRID, 0, GRID)]
    while stack:
        a, b, e, h, z, w = stack.pop()
        leaves += 1
        if 128*(n-1)*h**m < 127*GRID**m:
            continue
        coeffs, f = angles(a, b)
        dl, dh = moments(e, w), moments(h, z)
        upper = sum(hi*(top[1] if hi >= 0 else bottom[0])
                    for (lo, hi), bottom, top in zip(coeffs, dl, dh))
        # bracket and f both have units SCALE here.
        bracket = (127*reciprocal_sum(h))//128 - ((upper+SCALE-1)//SCALE)
        if bracket > 0 or f*GRID + (GRID-e)*min(bracket, 0) > 0:
            continue

        # These scores choose a dimension only. The certificate is the two
        # exact tests above, and both children of every split are visited.
        middle = moments(h, w)
        angle_score = sum((hi-lo)*top[1] for (lo, hi), top in zip(coeffs, dh))
        z_score = sum(max(abs(lo), abs(hi))*(top[1]-mid[0])
                      for (lo, hi), top, mid in zip(coeffs, dh, middle))
        e_score = sum(max(abs(lo), abs(hi))*(mid[1]-bot[0])
                      for (lo, hi), mid, bot in zip(coeffs, middle, dl))
        e_score += SCALE**2*(h-e)*m*(m+1)//(2*GRID)
        pairs = [(a, b), (e, h), (z, w)]
        scores = (angle_score, e_score, z_score)
        choices = [i for i, (low, high) in enumerate(pairs) if high-low >= 2]
        assert choices, (n, a, e, z, f, bracket)
        i = max(choices, key=lambda j: scores[j])
        coords = [a, b, e, h, z, w]
        midpoint = sum(pairs[i])//2
        first, second = coords.copy(), coords.copy()
        first[2*i+1] = second[2*i] = midpoint
        smallest_width = min(smallest_width, midpoint-pairs[i][0])
        stack.extend([first, second])
    print(f"n={n:2d} boxes={leaves:6d} smallest split width={Q(smallest_width,GRID)}",
          flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("n", type=int, nargs="*")
    for order in parser.parse_args().n or range(2, 19):
        certify(order)

