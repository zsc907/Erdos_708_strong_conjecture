"""Verify exact-valuation Hall bounds for two-power anchors with bases at least 11."""

from bisect import bisect_right
from fractions import Fraction
from math import isqrt
from pathlib import Path
from runpy import run_path


def ceiling(x):
    return -(-x.numerator // x.denominator)


def cube_root_floor(x):
    low, high = 0, isqrt(x)+1
    while high-low > 1:
        middle = (low+high)//2
        if middle**3 <= x:
            low = middle
        else:
            high = middle
    return low


def prime_power_error_upper(length, log_upper):
    """Upper bound on log(N)*(number of nonprime prime powers <= N)/N."""
    return (Fraction(2512, 1000*isqrt(length))
            + Fraction(3768, 1000*cube_root_floor(length**2))
            + Fraction(5024, 693)*log_upper/isqrt(isqrt(length**3)))


def verify_analytic_constants():
    assert Fraction(10,11)*(1-Fraction(1,60185))-Fraction(3,60185) > Fraction(909,1000)
    assert Fraction(3_000, 60185*Fraction(909,1000)) < 1
    assert prime_power_error_upper(60_000, Fraction(1101,100)) < Fraction(35,1000)
    assert prime_power_error_upper(120_000, Fraction(117,10)) < Fraction(23,1000)
    assert Fraction(13,11)*prime_power_error_upper(240_000, Fraction(124,10)) < Fraction(18,1000)
    assert Fraction(10,127)+prime_power_error_upper(10**6, Fraction(1382,100))/Fraction(138,10) < Fraction(792,10000)

    z = Fraction(24,10)-1+Fraction(1,2*11**2)
    u1 = (z+Fraction(10,99))/Fraction(909,1000)
    u2 = (z+Fraction(5,99))/Fraction(909,1000)
    u3 = Fraction(1001,1000)*z+Fraction(1101,9900)
    common = Fraction(909,1000)*Fraction(121,400)
    for t, u, target in ((11,u1,Fraction(647,1000)), (11,u2,Fraction(813,1000)), (13,u3,Fraction(1018,1000))):
        assert t*common*(1-u/320)**256 > target  # A rational lower bound for exp(-4*u/5).


def verify():
    source = run_path(str(Path(__file__).with_name('erdos708_small_prime_exclusion.py')))
    limit = 1_000_000
    primes = [p for p in source['primes_through'](limit) if p >= 11]
    scale = 1 << 40
    q_limit = 60184
    pp = []
    for p in primes:
        x = p
        while x <= limit:
            pp.append(x)
            x *= p
    pp.sort()
    total = 0
    checks = 0
    for j, q in enumerate(primes[:bisect_right(primes, q_limit)]):
        total += (scale+q-1)//q
        if q < 13:
            continue
        # For a fixed q the Jensen bound is weakest at p=11.
        reciprocal = Fraction(total, scale)-Fraction(1, 11)-Fraction(1, q)
        count = j-1
        delta = Fraction(10*(q-1), 11*q)
        powers_below = bisect_right(pp, q)
        lo = q+1
        while lo <= limit:
            hi = min(limit, lo+lo//20)
            exact_density = delta-Fraction(3, lo)
            mean = min(reciprocal+Fraction(count, lo), delta*reciprocal+Fraction(4*count, lo))/exact_density
            exponent = ceiling(mean*scale)
            demand = bisect_right(pp, hi)-powers_below
            denominator = 20*scale
            assert 0 <= exponent < denominator
            assert (demand*exact_density.denominator*400*denominator**16
                    <= 121*lo*exact_density.numerator*(denominator-exponent)**16), (q, lo, hi)
            checks += 1
            lo = hi+1
        # Dusart plus the prime-power error gives Pi_pp(N)/N < 0.0792
        # for every N >= 10^6. The certified weight increases with N.
        ell = delta-Fraction(3,limit)
        mean = min(reciprocal+Fraction(count,limit),delta*reciprocal+Fraction(4*count,limit))/ell
        assert Fraction(121,400)*ell*(1-mean/20)**16 >= Fraction(792,10000), q

    print(f'Checked {checks} exact finite ranges and all quotient tails for q <= {q_limit}.')


if __name__ == '__main__':
    verify_analytic_constants()
    verify()
