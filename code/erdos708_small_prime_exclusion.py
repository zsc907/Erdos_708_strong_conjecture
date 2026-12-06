"""Integer certificates for the three-prime squarefree 2n bound."""

from bisect import bisect_right
from fractions import Fraction
from math import isqrt


SCALE = 1 << 40
EXACT_LIMIT = 2_000_000
TAIL_START = 100_000_000_000


def primes_through(limit):
    sieve = bytearray(b'\x01') * (limit + 1)
    sieve[0:2] = b'\x00\x00'
    for p in range(2, isqrt(limit) + 1):
        if sieve[p]:
            sieve[p*p::p] = bytes((limit-p*p)//p + 1)
    return [p for p in range(2, limit + 1) if sieve[p]]


def twice_atanh_lower(z):
    power = z
    square = z*z // SCALE
    total = 0
    for j in range(10):
        total += 2*power // (2*j + 1)
        power = power*square // SCALE
    return total


LOG2_LOWER = twice_atanh_lower(SCALE // 3)


def log_lower(x):
    k = x.bit_length()-1
    power_of_two = 1 << k
    z = SCALE*(x-power_of_two) // (x+power_of_two)
    return k*LOG2_LOWER + twice_atanh_lower(z)


def prime_count_upper(x, primes):
    if x <= EXACT_LIMIT:
        return bisect_right(primes, x)
    # Dusart, arXiv:1002.0442, equation (6.6), for x > 60184.
    return 10*x*SCALE // (10*log_lower(x)-11*SCALE)


def rough_semiprime_upper(x, s, primes):
    stop = bisect_right(primes, isqrt(x))
    begin = bisect_right(primes, s-1)
    return sum(prime_count_upper(x//primes[i], primes)-i-1 for i in range(begin, stop))


def verify(s, primes):
    events = bytearray(EXACT_LIMIT + 1)
    for i in range(bisect_right(primes, s-1), bisect_right(primes, isqrt(EXACT_LIMIT))):
        p = primes[i]
        for q in primes[i+1:bisect_right(primes, EXACT_LIMIT//p)]:
            events[p*q] = 1
    count = 0
    for x, event in enumerate(events):
        if event:
            count += 1
            assert count <= x//s, (s, x, count)

    low = EXACT_LIMIT+1
    checks = 0
    minimum_margin = None
    while low <= TAIL_START:
        high = min(TAIL_START, low + low//32)
        count = rough_semiprime_upper(high, s, primes)
        margin = low//s-count
        assert margin >= 0, (s, low, high, count)
        minimum_margin = margin if minimum_margin is None else min(minimum_margin, margin)
        checks += 1
        low = high+1
    print(f's={s}: count <= floor(X/{s}) through X={TAIL_START}, {checks} certified ranges, min margin {minimum_margin}')


def verify_weighted_hall(primes):
    q_limit = 60184
    N_limit = 1_000_000
    denominator = 20*SCALE
    weighted_denominator = 400*denominator**16
    reciprocal_sum = 0
    checks = 0
    for index, q in enumerate(primes[:bisect_right(primes, q_limit)], 1):
        if q < 11:
            continue
        reciprocal_sum += (SCALE+q-1)//q
        if q < 13:
            continue
        q_only = reciprocal_sum - (2*SCALE)//q
        lo = q+1
        while lo <= N_limit:
            hi = min(N_limit, lo+lo//20)
            demand = bisect_right(primes, hi)-index
            mean_upper = q_only+((index-6)*SCALE+lo-1)//lo
            assert 0 <= mean_upper < denominator
            assert demand*weighted_denominator <= 121*lo*(denominator-mean_upper)**16, (q, lo, hi)
            checks += 1
            lo = hi+1

    # Tail with q <= 60184 and interval quotient >= 10^6.
    assert 2*(reciprocal_sum + (bisect_right(primes, q_limit)*SCALE+N_limit-1)//N_limit) <= 3*SCALE
    assert 5*log_lower(N_limit) > 69*SCALE
    assert 10*400*40**16 < 127*121*37**16

    # Simple constants used for q > 60184 and the rough-semiprime tail.
    assert log_lower(q_limit+1) > 11*SCALE
    assert log_lower(TAIL_START) > 25*SCALE
    assert log_lower(2)*1000 > 693*SCALE
    assert 9*619**64 > 640**64  # exp(2.1) <= (1-2.1/64)^(-64) < 9.
    assert 13*121*1839**16 > 400*2000**16
    terms = [Fraction(1)]
    for i in range(1, 9):
        terms.append(terms[-1]*Fraction(12, 5*i))
    assert sum(terms) > 11  # exp(2.4) > 11.
    terms = [Fraction(1)]
    for i in range(1, 17):
        terms.append(terms[-1]*Fraction(161, 50*i))
    assert sum(terms) > 25  # exp(3.22) > 25.
    terms = [Fraction(1)]
    for i in range(1, 5):
        terms.append(terms[-1]*Fraction(4, 5*i))
    assert sum(terms) > Fraction(20, 9)
    for s, excluded_reciprocals in [(5, Fraction(5, 6)), (7, Fraction(31, 30))]:
        upper = (Fraction(4, 3)*Fraction(322, 100)-Fraction(2, 3)*Fraction(693, 1000)
                 + Fraction(4, 3)*(Fraction(262, 1000)-excluded_reciprocals) + Fraction(28, 3*25**2))
        assert Fraction(1256, 1000)*upper/25 < Fraction(1, s)
    print(f'Weighted Hall: {checks} exact ranges verified, all q <= {q_limit} through quotient {N_limit}.')


if __name__ == '__main__':
    primes = primes_through(EXACT_LIMIT)
    for s in (5, 7):
        verify(s, primes)
    verify_weighted_hall(primes)
