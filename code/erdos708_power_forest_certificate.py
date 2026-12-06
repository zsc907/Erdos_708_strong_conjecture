"""Rank-weight and finite deletion certificates for the three-base upper bound."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from itertools import accumulate
from pathlib import Path
from runpy import run_path


CHECKS = run_path(str(Path(__file__).with_name('erdos708_power_hall_checks.py')))
BASE = run_path(str(Path(__file__).with_name('erdos708_small_prime_exclusion.py')))
SIEVE = run_path(str(Path(__file__).with_name('erdos708_triple_counterexample_sieve.py')))
SCALE = BASE['SCALE']
LIMIT = 1_000_000
PRIMES = BASE['primes_through'](LIMIT)
POWERS = defaultdict(list)
for p in PRIMES:
    value = p
    while value <= LIMIT:
        POWERS[p].append(value)
        value *= p
ALL_POWERS = sorted(x for values in POWERS.values() for x in values)


@cache
def coprime_prefix(p, q):
    row = [int(bool(k % p and k % q)) for k in range(p*q)]
    return list(accumulate(row*2, initial=0))


@cache
def coprime_bounds(p, q, N):
    prefix = coprime_prefix(p, q)
    period = p*q
    repeats, left = divmod(N, period)
    counts = [prefix[i+left]-prefix[i] for i in range(period)]
    return repeats*prefix[period]+min(counts), repeats*prefix[period]+max(counts)


def count_powers(q, N):
    return bisect_right(ALL_POWERS, N)-bisect_right(ALL_POWERS, q)


def check_small_second_base():
    # The only pair with second base 3 is (2,3), and its forest weight is 1.
    for N in range(4, 2000):
        demand = count_powers(3,N)-sum(bisect_right(POWERS[p],N)-bisect_right(POWERS[p],3) for p in (2,3))
        assert coprime_bounds(2,3,N)[0] >= demand
    assert (Fraction(1256,1000)+CHECKS['prime_power_error_upper'](2000,Fraction(761,100)))/Fraction(76,10) < Fraction(1,3)-Fraction(3,2000)


def rank_failures():
    possible = []
    reciprocal = 0
    for index, q in enumerate(PRIMES[:bisect_right(PRIMES, 60184)], 1):
        reciprocal += (SCALE+q-1)//q
        if q <= 3:
            continue
        S = Fraction(reciprocal, SCALE)-Fraction(1,2)-Fraction(1,q)
        m = index-2
        delta = Fraction(q-1,2*q)
        lo = q+1
        while lo <= LIMIT:
            hi = min(LIMIT, lo+lo//20)
            ell = delta-Fraction(3,lo)
            demand = count_powers(q,hi)
            C = min(S+Fraction(m,lo),delta*S+Fraction(4*m,lo))
            if demand and (ell <= 0 or demand*(ell+C) > lo*ell**2):
                possible.extend((q,N) for N in range(lo,hi+1))
            lo = hi+1
        ell = delta-Fraction(3,LIMIT)
        assert ell**2/(ell+S+Fraction(m,LIMIT)) > Fraction(792,10000)
    return possible


def unverified_anchors(possible):
    exceptional = defaultdict(set)
    remaining = 0
    for q, N in possible:
        smaller = PRIMES[:bisect_left(PRIMES, q)]
        for p in smaller:
            d0 = count_powers(q,N)-sum(bisect_right(POWERS[s],N)-bisect_right(POWERS[s],q) for s in (p,q))
            if not d0:
                continue
            E = coprime_bounds(p,q,N)[0]
            C = sum(coprime_bounds(p,q,(N+s-1)//s)[1] for s in smaller if s != p)
            k = C//E
            numerator = (2*k+2)*E-C
            denominator = (k+1)*(k+2)
            if numerator >= d0*denominator:
                continue
            for P in POWERS[p][:bisect_left(POWERS[p], N)]:
                for Q in POWERS[q][:bisect_left(POWERS[q], N)]:
                    bound = max(P,Q)
                    demand = count_powers(bound,N)-sum(bisect_right(POWERS[s],N)-bisect_right(POWERS[s],bound) for s in (p,q))
                    if numerator >= demand*denominator:
                        continue
                    remaining += 1
                    pair = tuple(sorted((P, Q)))
                    e = P*Q
                    for M in range(e*N, e*(N+1)):
                        exceptional[M].add(pair)
    print(f'Rank weights certified except for {remaining} anchor-length combinations in {len(exceptional)} interval lengths.')
    return exceptional


def prime_power_triples(limit):
    components = sorted((x,p) for p, values in POWERS.items() for x in values if x <= limit//6)
    values = [x for x,p in components]
    result = []
    for i, (P,p) in enumerate(components):
        if P**3 > limit:
            break
        for j in range(i+1,len(components)):
            Q,q = components[j]
            if P*Q*Q > limit:
                break
            if p==q:
                continue
            for R,r in components[j+1:bisect_right(values,limit//(P*Q))]:
                if r not in (p,q):
                    result.append((P*Q*R,(P,Q,R),(p,q,r),(Q+R,P+R,P+Q)))
    return sorted(result)


def check_deletions(exceptional):
    triples = prime_power_triples(max(exceptional))
    union_floor = SIEVE['union_floor']
    degree_core = SIEVE['degree_core']
    failures = []
    checked = 0
    for i, (M, (P,Q,_), _, _) in enumerate(triples):
        if i == 0 or M not in exceptional or 2*(M-triples[i-1][0])>=P*Q:
            continue
        checked += 1
        cap = min((M-1)//2,i+1)
        candidates = []
        for a,parts,bases,_ in triples[:i+1]:
            x,y,z = parts
            if M//a*(x+y+z-2)>2*cap-2:
                continue
            minimum = (1+union_floor(M,x,y,z),1+union_floor(M,y,x,z),1+union_floor(M,z,x,y))
            if max(minimum)<=cap:
                candidates.append((a,parts,bases,minimum))
        while len(candidates)>1 and candidates[-1][0]==M:
            if 2*(M-candidates[-2][0])>=P*Q or not any(e[1][:2] in exceptional[M] for e in candidates):
                break
            new = degree_core(candidates,min(cap,len(candidates)))
            if len(new)==len(candidates):
                failures.append((M,len(new),sum(e[1][:2] in exceptional[M] for e in new)))
                break
            candidates = new
    print(f'Checked {checked} exceptional maxima; {len(failures)} retain an exceptional anchor.')
    print('First survivors:', failures[:30])
    return failures


def check_analytic_bounds():
    assert Fraction(10,127)+CHECKS['prime_power_error_upper'](LIMIT,Fraction(1382,100))/Fraction(138,10) < Fraction(792,10000)
    assert Fraction(4999,10000)**2/(Fraction(4999,10000)+Fraction(240,100)-Fraction(238,1000)+Fraction(1,242)+Fraction(10,99))*13 > Fraction(1042,1000)
    assert Fraction(1,2)*(1-Fraction(1,60185))-Fraction(3,60185) > Fraction(4999,10000)
    assert Fraction(13,11)*CHECKS['prime_power_error_upper'](60000,Fraction(1101,100)) < Fraction(42,1000)


if __name__ == '__main__':
    check_analytic_bounds()
    check_small_second_base()
    assert not check_deletions(unverified_anchors(rank_failures()))
