"""Independent exact certificate with Bernstein angular bounds and rational arithmetic."""
from functools import lru_cache
from fractions import Fraction as Q
from math import comb, factorial
from sys import argv


def initial_bernstein(n):
    m = n-1
    # Ordinary powers on t in [0,1] for cos(k theta) with cos(theta)=2t-1.
    polys = [[1], [-1, 2]]
    for k in range(2, n):
        row = [0]*(k+1)
        for i, v in enumerate(polys[-1]):
            row[i] -= 2*v
            row[i+1] += 4*v
        for i, v in enumerate(polys[-2]):
            row[i] -= v
        polys.append(row)
    matrix = []
    for k in range(1, n):
        matrix.append(tuple(Q(2*(n-k),n)*sum(Q(v*comb(i,j),comb(m,j))
                            for j,v in enumerate(polys[k][:i+1]))
                            for i in range(n)))
    return tuple(matrix + [tuple(1+sum(col) for col in zip(*matrix))])


def half(row, side):
    edge = []
    while row:
        edge.append(row[-1] if side else row[0])
        row = tuple((a+b)/2 for a,b in zip(row, row[1:]))
    return tuple(reversed(edge)) if side else tuple(edge)


def run(n):
    m = n-1
    @lru_cache(None)
    def rows(level, segment):
        if level == 0:
            return initial_bernstein(n)
        return tuple(half(r, segment%2) for r in rows(level-1,segment//2))

    @lru_cache(None)
    def angular(level, segment):
        return tuple((min(row),max(row)) for row in rows(level,segment))

    @lru_cache(None)
    def dvals(a,z):
        values = []
        for k in range(1,n):
            powers = range(m-k,-1,-2)
            coeff = [Q(factorial(m),factorial(j)*factorial(j+k)*factorial(p))*z**j
                     for j,p in enumerate(powers)]
            total = sum(coeff)
            if a == 1:
                v = sum(w*p for w,p in zip(coeff,powers))/total
            else:
                ratio = sum(w*a**p for w,p in zip(coeff,powers))/total
                v = (1-ratio)/(1-a)
            values.append(v)
        return values

    boxes = [(0, 0, Q(0), Q(1), Q(0), Q(1,4))]
    count = 0
    while boxes:
        lev, seg, lo, hi, za, zb = boxes.pop()
        count += 1
        if (n-1)*hi**m < Q(127,128):
            continue
        ang = angular(lev,seg)
        lows, highs = dvals(lo,zb), dvals(hi,za)
        upper = sum(ch*(dh if ch>=0 else dl)
                    for (_,ch),dl,dh in zip(ang,lows,highs))
        s = sum(lo**i for i in range(m))
        # Bound the unscaled expression directly. S_m and eta^m are
        # correlated; the following estimate allows independent endpoints.
        bracket = Q(127,128)*s - (hi if upper>=0 else lo)**m*upper
        base = max(0,ang[-1][0])*lo**m
        if bracket > 0 or base + min(0,bracket)*(1-lo) > 0:
            continue
        mid_d = dvals(hi,zb)
        weights = [max(abs(a),abs(b)) for a,b in ang[:-1]]
        ca = sum((b-a)*dh for (a,b),dh in zip(ang,highs))
        cz = sum(w*(h-v) for w,h,v in zip(weights,highs,mid_d))
        ce = sum(w*(v-l) for w,v,l in zip(weights,mid_d,lows))
        ce += (hi-lo)*m*m
        if ca >= max(cz,ce):
            assert lev < 35
            boxes += [(lev+1,2*seg+i,lo,hi,za,zb) for i in (0,1)]
        elif ce >= cz:
            mid = (lo+hi)/2
            assert hi-lo > Q(1,2**35)
            boxes += [(lev,seg,lo,mid,za,zb),(lev,seg,mid,hi,za,zb)]
        else:
            mid = (za+zb)/2
            assert zb-za > Q(1,2**35)
            boxes += [(lev,seg,lo,hi,za,mid),(lev,seg,lo,hi,mid,zb)]
    print(f"n={n:2d} independent rational boxes={count}",flush=True)
    for fn in (angular,rows,dvals):
        fn.cache_clear()


if __name__ == "__main__":
    for order in list(map(int,argv[1:])) or range(2,19):
        run(order)

