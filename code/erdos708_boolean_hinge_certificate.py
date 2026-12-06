"""Check the two Boolean hinge weights using only exact integer arithmetic."""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import gcd, isqrt, prod
from random import Random


LOW = Fraction(9, 7)
HIGH_TOP = LOW + Fraction(1, 2)
LARGE_CUTOFF = 196


def primes_through(maximum):
    return [p for p in range(2, maximum + 1) if all(p % q for q in range(2, isqrt(p) + 1))]


def support_options(length, prime_limit):
    choices = []
    for p in primes_through(prime_limit):
        powers = [1]
        power = p
        while power <= length:
            powers.append(power)
            power *= p
        choices.append(powers)
    for powers in product(*choices):
        yield tuple(sorted(d for d in powers if d > 1))


def local_weights(length, hits, canonical):
    """Return charges to eligible ordered pairs of distinct moduli."""
    count = len(hits)
    if canonical and count <= 2:
        return {}
    scale = Fraction(count - 2, count - 1) if canonical else 1
    charges = {}
    for position, j in enumerate(hits):
        eligible = [i for i in hits[:position] if i * i * j <= length]
        if canonical and position:
            assert eligible, (length, hits, j)
        for i in eligible:
            charges[i, j] = Fraction(scale, len(eligible))
    return charges


def block_weights(start, length, support, canonical=False):
    charges = Counter()
    totals = Counter()
    for x in range(start, start + length):
        hits = tuple(d for d in support if x % d == 0)
        local = local_weights(length, hits, canonical)
        count = len(hits)
        totals[count] += 1
        if canonical:
            assert sum(local.values()) == max(count - 2, 0)
        else:
            assert sum(local.values()) <= max(count - 1, 0)
        charges.update(local)
    return totals, charges


def verify_constants():
    for a, b in product(range(35), repeat=2):
        assert Fraction(a + b, (1 + a + b) * (1 + a)) <= Fraction(a, 4) + Fraction(b, 2)
    for d in range(2, 11):
        assert 7 * (len(primes_through(d)) - 1) <= 3 * d
    # For d >= 11, primes other than 2 and 3 lie in the two reduced classes modulo 6.
    assert Fraction(1, 11) + Fraction(1, 3) < Fraction(3, 7)
    assert LOW / 2 + Fraction(5, 14) == 1

    # Every retained modulus has a distinct prime divisor <= M/(d1*d2).
    # The two reduced classes modulo 6 give pi(x) <= x/3 + 2, and
    # M*(1/d1**2 + 1/d2**2)/6 >= M/(3*d1*d2) offsets x/3.
    margin = LOW - LOW * LOW / 6 - 1
    assert margin == Fraction(1, 98)
    assert HIGH_TOP < 3 and LARGE_CUTOFF * margin == 2
    print(f'High reciprocal mass: certified margin {margin} offsets the floor error for M >= {LARGE_CUTOFF}.')


def clipped_count(length, support):
    return sum(min(2, sum(x % d == 0 for d in support)) for x in range(1, length + 1))


def high_subset_check(length, support):
    chosen = []
    mass = Fraction(0)
    for d in support:
        chosen.append(d)
        mass += Fraction(1, d)
        if mass > LOW:
            break
    assert LOW < mass <= HIGH_TOP
    first = sum(length // d for d in chosen)
    pair = sum(length // (d * e) for j, e in enumerate(chosen) for d in chosen[:j])
    exact_moment = first - Fraction(pair, 3)
    clipped = clipped_count(length, chosen)
    assert clipped >= exact_moment >= length * (mass - mass * mass / 6) - len(chosen)
    return exact_moment >= length


def verify_case(length, support, phases):
    mass = sum(Fraction(1, d) for d in support)
    canonical, wanted = block_weights(1, length, support, canonical=True)
    demand = sum(n * max(t - 2, 0) for t, n in canonical.items())
    high = mass > LOW
    exact_high = high_subset_check(length, support) if high else False
    comparisons = 0
    for start in phases:
        actual, supply = block_weights(start, length, support)
        assert sum(n * max(t - 1, 0) for t, n in actual.items()) >= demand, (length, support, start)
        for d in support:
            actual_count = (start + length - 1) // d - (start - 1) // d
            assert actual_count - length // d in (0, 1)
        if mass <= LOW:
            for (i, j), required in wanted.items():
                assert supply[i, j] >= required, (length, support, start, i, j)
                comparisons += 1
    return len(phases), comparisons, high, exact_high


def first_crossing_prefixes(length):
    """Enumerate every pairwise coprime prefix that first crosses LOW."""
    reciprocal = {d: Fraction(1, d) for d in range(2, length + 1)}

    def extend(prefix, mass, choices):
        if mass > LOW:
            yield prefix
            return
        if mass + sum(reciprocal[d] for d in choices) <= LOW:
            return
        for index, d in enumerate(choices):
            later = [e for e in choices[index + 1:] if gcd(d, e) == 1]
            yield from extend((*prefix, d), mass + reciprocal[d], later)

    for d1 in range(2, length + 1):
        if d1**3 >= length:
            break
        for d2 in range(d1 + 1, isqrt(length // d1) + 1):
            if gcd(d1, d2) != 1:
                continue
            cap = length // (d1 * d2)
            choices = [d for d in range(d2 + 1, cap + 1) if gcd(d1 * d2, d) == 1]
            yield from extend((d1, d2), reciprocal[d1] + reciprocal[d2], choices)


def verify_finite_remainder():
    cases = active_lengths = 0
    worst = (LARGE_CUTOFF, 0, ())
    for length in range(1, LARGE_CUTOFF):
        found = False
        for prefix in first_crossing_prefixes(length):
            found = True
            clipped = clipped_count(length, prefix)
            assert clipped >= length, (length, prefix, clipped)
            worst = min(worst, (clipped - length, length, prefix))
            cases += 1
        active_lengths += found
    assert cases > 0
    slack, length, prefix = worst
    print(f'Finite remainder: {cases} crossing prefixes over {active_lengths} lengths below {LARGE_CUTOFF}.')
    print(f'Minimum slack {slack} at M={length}, prefix={prefix}.')


def verify_intervals():
    random = Random(708)
    supports = phases = comparisons = high = exact_high = 0
    domains = [(m, m, True) for m in range(1, 11)]
    domains += [(m, 13, False) for m in (15, 21, 30, 36, 48, 64, 90)]
    for length, prime_limit, exhaustive in domains:
        for support in support_options(length, prime_limit):
            period = prod(support)
            if exhaustive:
                starts = range(1, period + 1)
            else:
                starts = {1, 2, length, period - length // 2, period}
                starts.update(random.randrange(1, period + 1) for _ in range(5))
                starts = sorted({(start - 1) % period + 1 for start in starts})
            phase_count, edge_count, high_case, moment_sufficient = verify_case(length, support, starts)
            supports += 1
            phases += phase_count
            comparisons += edge_count
            high += high_case
            exact_high += moment_sufficient
    assert high > 0 and exact_high > 0
    print(f'Checked {supports} supports, {phases} support/phase pairs, and {comparisons} positive-edge comparisons.')
    print(f'Checked {high} high-mass supports; exact first and second moments suffice in {exact_high}.')


if __name__ == '__main__':
    verify_constants()
    verify_finite_remainder()
    verify_intervals()
