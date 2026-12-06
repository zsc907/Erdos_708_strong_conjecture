"""Exact endpoint checks for the projected price comparison in Erdős 708."""

from fractions import Fraction as F
from functools import total_ordering
from itertools import combinations_with_replacement, product


def water(prices):
    """Solve v + sum(min(x,v) for x in prices) = 1."""
    mass = F(1)
    ordered = sorted(prices)
    for i, price in enumerate(ordered):
        level = mass / (1 + len(ordered) - i)
        if price >= level:
            return level
        mass -= price
    return mass


def packed(total, capacities):
    result = []
    for cap in capacities:
        current = min(total, cap)
        result.append(current)
        total -= current
        if not total:
            break
    assert not total
    return result


def rows(s):
    half = F(1, 2)
    t = (2 + s) / 6
    cap = 2 * s + 1 + 2 * max(t, 1 - s)
    half_caps = [half] * 12
    def old_level(r):
        return water(packed(r, half_caps))

    for low in (0, half):
        yield 1 + 2 * old_level(low), 2 + low, min(cap, 3 - s + low)
    for low in (half, 1, 3 * half, 2):
        yield 1 + 2 * old_level(low), 2 + low, cap
    yield 2, F(5, 2), cap
    for low in (1, 3 * half, 2):
        v = old_level(low - 1)
        yield v + min(half, v) + min(1, low - half), 1 + low, cap
    yield 2, 2, cap

    # Two high prices. j counts the low prices at or above t.
    end = F(11, 5)
    for j in range(4):
        top = half if j else t
        capacities = [half] * max(0, j - 1) + [t] * 12
        cuts = {top, F(1), F(2), end, cap - 2 + j * s / 2}
        partial = top
        for item in capacities:
            partial += item
            cuts.add(partial)
        for low in sorted(cuts):
            if top <= low <= end:
                v = water(packed(low - top, capacities))
                yield (2 * v + min(1, low), 2 + min(2, low),
                       min(cap, 2 + low - j * s / 2))
    # At least four counted prices. All low capacities may be half.
    cuts = {4 * t, F(2), end, cap - 2 + 2 * s}
    for low in sorted(cuts):
        if 4 * t <= low <= end:
            yield (1 + 2 * old_level(low - half), 2 + min(2, low),
                   min(cap, 2 + low - 2 * s))
    yield F(7, 5), 4, cap


def check(s, weights):
    assert sum(weights) == 1 and min(weights) >= 0
    vertices = list(rows(s))
    values = [sum(p * a for p, a in zip(weights, row)) for row in vertices]
    return len(vertices), max(values)


def threshold_data(s):
    band = (2 + s) / 6
    return band, 2 * s + 1 + 2 * max(band, 1 - s)


def row_fees(prices, from_left, parameters):
    """Evaluate the original fee definitions at one-sided limits of prices."""
    ordered = sorted(prices, reverse=True) + [F(0)] * 3
    level = water(ordered[3:])
    high = sum(w for w in prices if w > F(1, 2))
    cost = sum(prices)
    fees = [min(ordered[0], level) + min(ordered[1], level)
            + min(1, sum(ordered[2:])), min(2, high) + min(2, cost-high)]
    for s in parameters:
        band, _ = threshold_data(s)
        def label(w, left):
            if w < band or (w == band and left):
                return F(0)
            return F(1, 2) + min(F(1, 2), max(0, w-1+band)/s)
        primary = sum(label(w, left) for w,left in zip(prices, from_left))
        residual = cost - s*primary
        charge = s*max(0, primary-2) + max(0, residual-1-2*max(band, 1-s))
        fees.append(cost-charge)
    return fees


def multiple_rows(parameters):
    """Descending thresholds. Counts are nondecreasing and stop at four."""
    bands, bounds = zip(*(threshold_data(s) for s in parameters))
    half = F(1, 2)
    for low in (0, half):
        yield (3 - 2 * low, 2 + low,
               *(min(bound, 3 - s + low) for s, bound in zip(parameters, bounds)))
    for u, q in [(2, F(5, 2)), (F(5, 3), 3), (F(3, 2), F(7, 2)),
                 (F(7, 5), 4), (2, 2), (F(5, 3), 3)]:
        yield u, q, *bounds
    end = F(11, 5)
    for counts in combinations_with_replacement(range(5), len(parameters)):
        capacities = [min([half] + [b for j, b in zip(counts, bands) if j < min(4, k)])
                      for k in range(1, 13)]
        top = capacities[0]
        lower = max([top] + [j * b for j, b in zip(counts, bands)])
        cuts = {lower, F(1), F(2), end}
        cuts.update(c - 2 + j * s / 2 for c, j, s in zip(bounds, counts, parameters))
        partial = top
        for cap in capacities[1:]:
            partial += cap
            cuts.add(partial)
        for low in sorted(cuts):
            if lower <= low <= end:
                u = 2 * water(packed(low - top, capacities[1:])) + min(1, low)
                yield (u, 2 + min(2, low),
                       *(min(c, 2 + low - j * s / 2)
                         for c, j, s in zip(bounds, counts, parameters)))
    yield F(7, 5), 4, *bounds


def four_thresholds(parameters):
    bounds = [threshold_data(s)[1] for s in parameters]
    previous = [F(1), *parameters[:-1]]
    drops = [c - 4 + j*s/2 for j, (s, c) in enumerate(zip(parameters, bounds), 1)]
    relative = [(v-s)/(12*d) for s, v, d in zip(parameters, previous, drops)]
    u0 = F(7, 6) + sum(parameters) / 12
    p = 2/(5-u0 + sum(r*(5-s-c) for r,s,c in zip(relative, parameters, bounds)))
    z = [p*r for r in relative]
    q = 1-p-sum(z)
    weights = [p, q, *z]
    best = 2+p+sum(k*(1-s) for k,s in zip(z, parameters))
    vertices = list(multiple_rows(parameters))
    assert min(weights) >= 0 and max(sum(a*b for a,b in zip(row, weights))
                                      for row in vertices) == best
    mass = (4-best)/2
    switches = [(mass*(3-s)+(1-mass)*c-best)/((1-mass)*d)
                for s,c,d in zip(parameters, bounds, drops)]
    assert all(0 <= x <= 1 for x in switches) and 0 <= mass <= 1
    average = [mass*x for x in row_fees([F(1)]*3, [False]*3, parameters)]
    for bits in product(range(2), repeat=4):
        probability = 1-mass
        low = []
        for bit, m, v, s in zip(bits, switches, previous, parameters):
            probability *= m if bit else 1-m
            low.append((2+(v if bit else s))/6)
        remainder = 2-sum(low)
        assert 0 <= remainder < min(F(1, 5), threshold_data(parameters[-1])[0])
        u = F(3, 2)-remainder/2
        costs = row_fees([F(1), F(1), *low, remainder],
                         [False, False, *([True]*4), False], parameters)
        assert costs == [u, 4, *(c-bit*d for c,bit,d in zip(bounds,bits,drops))]
        for i, cost in enumerate(costs):
            average[i] += probability*cost
    assert all(charge == best for charge in average)
    return len(vertices), best, weights


def affine_slices(groups, low, high):
    """Vertices of simultaneous minima of lists of affine functions."""
    cuts = {low, high}
    for group in groups:
        for a, b in group:
            for c, d in group:
                if a != c:
                    cross = (d-b)/F(a-c)
                    if low <= cross <= high:
                        cuts.add(cross)
    for x in cuts:
        yield [min(a*x+b for a,b in group) for group in groups]


def endpoint_rows(delta):
    s = 1-2*delta
    cap = 4-4*delta
    yield F(6, 5), 4, cap
    yield 2, 2, cap
    yield 2, F(5, 2), cap
    yield F(5, 3), 3, cap
    for m in range(10):
        for n in range(10-m):
            h = 3+m
            k = 1+m+n
            for r in range(h+1):
                tops = [1 if i<r else 1-delta for i in range(3)]
                price = h-(h-r)*delta
                residual = 2*delta*r+F(h-r,2)
                l0 = 1+F(n,2)
                groups = [[(1,0),(0,tops[0])], [(1,0),(0,tops[1])],
                          [(0,1),(-k,tops[2]+m+l0)], [(0,4),(-k,2+l0)],
                          [(0,cap),(-k,2*s+residual+n*delta+1),(-k,price+l0)]]
                upper = min(F(1,k), F(1,2) if n or m else F(1))
                for x,y,last,q,v in affine_slices(groups,F(1,10),upper):
                    yield x+y+last, q, v
    for r in range(3):
        price = 2-(2-r)*delta
        residual = 2*delta*r+F(2-r,2)
        for n in range(1,11):
            l0 = 1+F(n,2)
            groups = [[(2,1),(2-n,l0)], [(0,2+price),(-n,price+l0)],
                      [(0,cap),(-n,2*s+residual+n*delta+1),(-n,price+l0)]]
            yield from affine_slices(groups,F(1,10),F(1,n))


def endpoint_check(delta):
    den = 36-129*delta+60*delta**2
    p = (20-75*delta+20*delta**2)/den
    z = 24*delta/den
    weights = (p,1-p-z,z)
    best = 2+p+2*delta*z
    rows = list(endpoint_rows(delta))
    assert max(sum(a*b for a,b in zip(weights,row)) for row in rows) == best
    return len(rows), best, weights


@total_ordering
class RootValue:
    """a+b*d for a quadratic whose unique root in [0,1/10] is d."""
    polynomial = (178,104,5)
    def __init__(self, a=0, b=0):
        if isinstance(a, RootValue):
            self.a, self.b = a.a, a.b
        else:
            self.a, self.b = F(a), F(b)

    def __add__(self, other):
        v = RootValue(other)
        return RootValue(self.a+v.a, self.b+v.b)

    __radd__ = __add__

    def __neg__(self):
        return RootValue(-self.a, -self.b)

    def __sub__(self, other):
        return self + -RootValue(other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        v = RootValue(other)
        lead,linear,constant = self.polynomial
        tail = self.b*v.b/lead
        return RootValue(self.a*v.a-constant*tail, self.a*v.b+self.b*v.a+linear*tail)

    __rmul__ = __mul__

    def __truediv__(self, other):
        v = RootValue(other)
        lead,linear,_ = self.polynomial
        conjugate = RootValue(v.a+v.b*F(linear,lead),-v.b)
        norm = (v*conjugate).a
        assert norm != 0
        return self*conjugate*F(1,norm)

    def __rtruediv__(self, other):
        return RootValue(other)/self

    def __pow__(self, n):
        assert n == 2
        return self*self

    def __eq__(self, other):
        v = RootValue(other)
        return (self.a,self.b) == (v.a,v.b)

    def __hash__(self):
        return hash(self.a) if not self.b else hash((self.a,self.b))

    def __lt__(self, other):
        v = self-other
        if not v.b:
            return v.a < 0
        crossing = -v.a/v.b
        lead,linear,constant = self.polynomial
        # The polynomial decreases on [0,1/10] and changes sign there.
        smaller = crossing >= F(1,10) or (crossing > 0 and
                  lead*crossing**2-linear*crossing+constant < 0)
        return smaller if v.b > 0 else not smaller


def linear_solve(equations):
    a = [[F(x) for x in row] for row in equations]
    for j in range(len(a)):
        pivot = next(i for i in range(j, len(a)) if a[i][j])
        a[j], a[pivot] = a[pivot], a[j]
        factor = a[j][j]
        a[j] = [x/factor for x in a[j]]
        for i in range(len(a)):
            if i != j:
                a[i] = [x-a[i][j]*y for x,y in zip(a[i],a[j])]
    return [row[-1] for row in a]


def near_fee_row(deltas, heights, half_count, tiny_total):
    # (threshold i) means a high price tending to 1-delta_i from below.
    high = [F(1) if i is None else 1-deltas[i] for i in heights]
    chunk = F(tiny_total)/20
    assert chunk < min(deltas)
    prices = high + [F(1,2)]*half_count + [chunk]*20
    total = sum(prices)
    fees = row_fees(prices, [False]*len(prices), [])
    for i, d in enumerate(deltas):
        s = 1-2*d
        primary = sum(1 if index is None or index < i else F(1,2) for index in heights)
        primary += half_count*F(1,2)
        residual = total-s*primary
        fees.append(total-s*max(0,primary-2)-max(0,residual-2))
    return fees


def multi_endpoint_check(mixed=False):
    deltas = [F(3,100),F(7,100),F(7,50)] if mixed else [F(1,25),F(9,100),F(4,25)]
    parameters = [F(41,50),F(17,25)] if mixed else []
    bands = [threshold_data(s)[0] for s in parameters]
    extras = [threshold_data(s)[1] for s in parameters]
    patterns = [([None]*3,0,0), ([None,0,0],0,deltas[0]), ([None,1,1],0,deltas[1])]
    shadows = [near_fee_row(deltas, hs, count, small) for hs,count,small in patterns]
    if mixed:
        for row,(hs,_,small) in zip(shadows,patterns):
            prices = [F(1) if i is None else 1-deltas[i] for i in hs] + [F(small)/20]*20
            row.extend(row_fees(prices,[False]*len(prices),parameters)[2:])
        for hs,counts in [([1,2,2],[1,3]),([1,1,2],[2,3]),
                          ([1,2,2],[1,2]),([1,1,2],[1,3])]:
            low = [min([F(1,2)]+[b for b,j in zip(bands,counts) if k>=j]) for k in range(4)]
            small = 2-sum(low)
            prices = [1-deltas[i] for i in hs]+low+[small/20]*20
            fees = row_fees(prices,[False]*3+[True]*4+[False]*20,parameters)
            first = fees[:2]
            for i,d in enumerate(deltas):
                s = 1-2*d
                paid = s*sum(1 if index<i else F(1,2) for index in hs)
                paid += sum(max(0,w-d) for w in prices[3:])
                first.append(sum(prices)-max(0,paid-2*s)-max(0,sum(prices)-paid-2))
            shadows.append(first+fees[2:])
    else:
        shadows.extend(near_fee_row(deltas,hs,4,0) for hs in [[1,2,2],[1,1,1]])
    dim = len(shadows)
    def balance(rows):
        return linear_solve([[r[i]-rows[0][i] for i in range(dim)]+[0] for r in rows[1:]]
                            +[[1]*dim+[1]])
    weights = balance(shadows)
    witness = balance(list(zip(*shadows)))
    assert min(weights+witness) >= 0
    best = sum(a*b for a,b in zip(weights,shadows[0]))
    assert all(sum(a*b for a,b in zip(witness,col)) == best for col in zip(*shadows))
    scales = [1-2*d for d in deltas]
    caps = [4-4*d for d in deltas]
    def cost(row):
        return sum(a*b for a,b in zip(weights,row))
    def cheap_bound(groups, lo, hi):
        return [min(max(a*lo+b,a*hi+b) for a,b in group) for group in groups]
    assert max(cost([u,q,*caps,*extras]) for u,q in
               [(F(5,4),4),(2,2),(2,F(5,2)),(F(5,3),3)]) <= best
    checked = 0
    for h in range(2,11):
        m = max(0,h-3)
        for n in range(1 if h==2 else 0, 9 if h==2 else 8-m):
            k = n if h==2 else 1+m+n
            l0 = 1+F(n,2)
            # Before distinguishing the high prices, discard cells with slack.
            if cost([1+F(2,k),2+min(2,l0-F(k,8)),*caps,*extras]) <= best:
                continue
            for rs in combinations_with_replacement(range(h+1),len(deltas)):
                high = [min([F(1)]+[1-d for d,r in zip(deltas,rs) if r<=i]) for i in range(h)]
                total = sum(high)
                primary = [F(h+r,2) for r in rs]
                for counts in combinations_with_replacement(range(n+1),len(bands)):
                    l0 = 1+sum(min([F(1,2)]+[b for b,j in zip(bands,counts) if i>=j])
                               for i in range(n))
                    fees = [[(0,c),(-k,2*s+total-s*p+n*d+1),(-k,total+l0)]
                            for c,s,p,d in zip(caps,scales,primary,deltas)]
                    for s,b,j,c in zip(parameters,bands,counts,extras):
                        remaining = sum(w-s/2-min(s/2,max(0,w-1+b)) for w in high)
                        fees.append([(0,c),(-k,2*s+remaining+l0-j*s/2),(-k,total+l0)])
                    if h==2:
                        groups = [[(2,1),(2-k,l0)],[(0,total+2),(-k,total+l0)],*fees]
                        if mixed and cost(cheap_bound(groups,F(1,8),F(1,k))) <= best:
                            continue
                        for row in affine_slices(groups,F(1,8),F(1,k)):
                            assert cost(row) <= best
                            checked += 1
                    else:
                        groups = [[(1,0),(0,high[0])],[(1,0),(0,high[1])],
                                  [(0,1),(-k,sum(high[2:])+l0)],[(0,4),(-k,2+l0)],*fees]
                        upper = min(F(1,k),F(1,2) if m or n else F(1))
                        if mixed:
                            x,y,last,q,*parts = cheap_bound(groups,F(1,8),upper)
                            if cost([x+y+last,q,*parts]) <= best:
                                continue
                        for x,y,last,q,*values in affine_slices(groups,F(1,8),upper):
                            assert cost([x+y+last,q,*values]) <= best
                            checked += 1
    return checked,best,weights,witness


def continuous_projection_obstruction():
    # Deficits and the low prices in the second block are given in thousandths.
    scale = 1000
    rows = []
    def insert(high, low, extra, mass):
        rows.append(([F(w,scale) for w in high+low]+[F(extra,16*scale)]*16, mass))
    for d,mass in [(0,435614),(20,114436),(40,40777),(60,44484),
                   (80,48720),(100,52973),(120,4456)]:
        insert([scale,scale-d,scale-d],[],d,mass)
    for d,e,u,v,mass in [
        (120,160,426,450,61951),(120,180,426,450,32611),(140,180,426,450,30255),
        (140,200,426,450,42061),(140,200,434,450,40742),(140,200,434,458,11420),
        (140,200,442,458,16005),(140,220,442,458,4211),(140,220,450,458,671),
        (160,220,442,482,794),(160,220,450,458,4487),(160,220,450,466,9969),
        (160,220,450,474,3363)]:
        insert([scale-d,scale-e,scale-e],[u,u,v,v],2*(scale-u-v),mass)
    assert sum(m for _,m in rows) == 10**6
    values = {w for row,_ in rows for w in row}
    ds = {F(0),F(1,4)} | {v for w in values for v in (w,1-w) if 0<v<F(1,4)}
    ss = {F(1,2),F(4,7),F(1)} | {v for w in values for v in
                                   (6*w-2,4-6*w,3*w-2) if F(1,2)<v<1}
    fixed = [row_fees(row,[False]*len(row),[]) for row,_ in rows]
    checks = [sum(cost[j]*m for cost,(_,m) in zip(fixed,rows)) for j in range(2)]
    for s in sorted(ss):
        b = (2+s)/6
        for exclude in (False,True):
            checks.append(sum(m*row_fees(row,[exclude]*len(row),[s])[-1] for row,m in rows))
    for d in sorted(ds):
        s = 1-2*d
        for include in (False,True):
            column = 0
            for row,m in rows:
                total = sum(row)
                paid = sum(s if w>1-d or (include and w==1-d)
                           else min(s/2,max(0,w-d)) for w in row)
                column += m*(total-max(0,paid-2*s)-max(0,total-paid-2))
            checks.append(column)
    return len(checks),min(checks)/10**6


def capacity_rows(delta):
    s, cap = 1-2*delta, 4-4*delta
    yield F(5,4), F(3), cap
    yield F(2), F(5,2), cap
    for h in range(2,11):
        m = max(0,h-3)
        for n in range(1 if h==2 else 0,9 if h==2 else 8-m):
            k = n if h==2 else 1+m+n
            for r in range(h+1):
                high = [1 if i<r else 1-delta for i in range(h)]
                total = sum(high)
                l0 = 1+F(n,2)
                j = [(0,cap),(-k,2*s+total-s*F(h+r,2)+n*delta+1),(-k,total+l0)]
                if h==2:
                    groups = [[(2,1),(2-k,l0)],[(0,total+1),(-k,total+l0)],j]
                    yield from affine_slices(groups,F(1,8),F(1,k))
                else:
                    capacity = [(0,2)] if h>=4 else [
                        (0,2+(total-F(3,2))/3),(-k,F(3,2)+l0+(total-F(3,2))/3)]
                    groups = [[(1,0),(0,high[0])],[(1,0),(0,high[1])],
                              [(0,1),(-k,sum(high[2:])+l0)],capacity,j]
                    upper = min(F(1,k),F(1,2) if m or n else F(1))
                    for x,y,last,rfee,jfee in affine_slices(groups,F(1,8),upper):
                        yield x+y+last, rfee, jfee


def optimized_capacity_check():
    previous = RootValue.polynomial
    RootValue.polynomial = (46,36,3)
    try:
        d = RootValue(0,1)
        z = 10*d/(12-33*d+14*d**2)
        p = (1-(F(1,2)+d)*z)/2
        weights = (p,1-p-z,z)
        best = 2+p+2*d*z
        rows = list(capacity_rows(d))
        assert max(sum(a*b for a,b in zip(weights,row)) for row in rows) == best
        obstruction = [(3,2,2+2*d), (3-2*d,2+d/3,3-d), (2,3,F(5,2)+d)]
        masses = [F(1,2)+5*d/6-7*d**2/3, F(1,2)-3*d, 1-10*d/3+14*d**2/3]
        assert min(masses)>0 and all(sum(a*b for a,b in zip(masses,c)) == best*sum(masses)
                                     for c in zip(*obstruction))
        return len(rows),float(best.a)+float(best.b)*(18-186**.5)/46
    finally:
        RootValue.polynomial = previous


def continuous_low_price_roots():
    """Enclose the two exponential roots using rational Taylor bounds."""
    def exp_bounds(value):
        term = total = F(1)
        for degree in range(1, 31):
            term = term * value / degree
            total += term
        tail = term * value / 31 / (1 - value / 32)
        return total, total + tail

    p_low, p_high = F(36011933605, 10**12), F(36011933606, 10**12)
    lower_exp, _ = exp_bounds(1 + p_low)
    _, upper_exp = exp_bounds(1 + p_high)
    assert 3 * (1-p_low)**2 * lower_exp > 8 - 4*p_low
    assert 3 * (1-p_high)**2 * upper_exp < 8 - 4*p_high

    xi_low, xi_high = F(1067658393941, 10**12), F(1067658393942, 10**12)
    lower_exp, _ = exp_bounds(xi_low)
    _, upper_exp = exp_bounds(xi_high)
    assert (2-xi_low) * lower_exp > 2 + 2*xi_low/3
    assert (2-xi_high) * upper_exp < 2 + 2*xi_high/3
    return (p_low/(2+2*p_low), p_high/(2+2*p_high)), (2/(2-xi_low), 2/(2-xi_high))


if __name__ == "__main__":
    parameter = F(3, 4)
    upper_weights = [F(6, 11), F(17, 44), F(3, 44)]
    count, best = check(parameter, upper_weights)
    assert best == F(41, 16)
    lower_weights = [F(23, 32), F(3, 16), F(3, 32)]
    obstruction = [(3, 2, F(9, 4)), (F(23, 16), 4, F(41, 12)),
                   (F(35, 24), 4, F(13, 4))]
    assert all(sum(p * x for p, x in zip(lower_weights, column)) == best
               for column in zip(*obstruction))
    print(f"{count} endpoint bounds. Primal and dual both {best}.")
    count, best, weights = four_thresholds([F(6, 7), F(3, 4), F(2, 3), F(3, 5)])
    print(f"Four thresholds: {count} endpoint bounds. Primal and dual both {best}.")
    print("Weights:", *(str(weight) for weight in weights))
    count, lower = continuous_projection_obstruction()
    assert lower > F(252945,100000)
    print(f"All mixtures of both continuous parameter families: {count} checks, lower bound {lower}.")
    count, best, weights = endpoint_check(F(1,19))
    assert best == F(27073,10605)
    print(f"Endpoint price projection: {count} endpoint bounds. Maximum {best}.")
    root = RootValue(0, 1)
    count, opt, _ = endpoint_check(root)
    assert opt == 2+(20-75*root+68*root**2)/(36-129*root+60*root**2)
    assert F(2552852366722,10**12) < opt < F(2552852366723,10**12)
    print(f"Single endpoint parameter optimized over 0 < d <= 1/4: {count} algebraic endpoints.")
    count,best,weights,witness = multi_endpoint_check()
    print(f"Three endpoint projections: {count} retained endpoint bounds. Primal/dual {best}.")
    print("Weights:", *(str(weight) for weight in weights))
    print("Dual masses:", *(str(weight) for weight in witness))
    count,best,weights,witness = multi_endpoint_check(mixed=True)
    print(f"Combined projections: {count} retained endpoint bounds. Primal/dual {best}.")
    print("Weights:", *(str(weight) for weight in weights))
    count, best = optimized_capacity_check()
    print(f"Real high-price column comparison: {count} algebraic endpoints. Full optimum {best:.13f}.")
    u_bounds, ratio_bounds = continuous_low_price_roots()
    print("Continuous low-price comparison: rational enclosures for the K=2 endpoint",
          *(str(value) for value in u_bounds), "and limiting price ratio",
          *(str(value) for value in ratio_bounds))
