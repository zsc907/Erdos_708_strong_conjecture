"""Exact deletion sieve for the slot-cover bound below the first six-prime modulus."""

import argparse
from collections import Counter
from functools import cache
from itertools import combinations, product
from math import gcd, isqrt, lcm, prod
from typing import NamedTuple


class Candidate(NamedTuple):
    value: int
    prime_count: int
    powers: list
    patterns: list
    max_gap: int


def prime_power_components(value):
    parts = []
    for prime in range(2, value + 1):
        if prime * prime > value:
            break
        power = 1
        while value % prime == 0:
            power *= prime
            value //= prime
        if power > 1:
            parts.append((power, prime))
    if value > 1:
        parts.append((value, value))
    return sorted(parts)


def union_terms(divisors):
    coefficients = Counter()
    for size in range(1, len(divisors) + 1):
        for subset in combinations(divisors, size):
            coefficients[lcm(*subset)] += (-1) ** (size + 1)
    return [(divisor, coefficient) for divisor, coefficient in coefficients.items() if coefficient]


def five_prime_patterns():
    full = (1 << 5) - 1
    singletons = [1 << index for index in range(5)]
    pairs = [left | right for left, right in combinations(singletons, 2)]
    # An intersecting edge family lies in a star or in a triangle.
    for cardinality in range(5):
        for blocked in combinations(pairs, cardinality):
            if any(not (left & right) for left, right in combinations(blocked, 2)):
                continue
            available = {0, *singletons, *(pair for pair in pairs if pair not in blocked)}
            available.update(full ^ pair for pair in blocked)
            yield tuple(
                mask for mask in range(1, full + 1)
                if mask not in available and all((mask ^ bit) in available for bit in singletons if mask & bit)
            )


FIVE_PRIME_PATTERNS = tuple(five_prime_patterns())


def forced_divisors(powers):
    if len(powers) == 3:
        yield [left * right for left, right in combinations(powers, 2)]
    elif len(powers) == 4:
        # The forced triangle is also tested as a separate three-prime pattern.
        for index, center in enumerate(powers):
            others = powers[:index] + powers[index + 1:]
            yield [center * power for power in others] + [prod(others)]
    else:
        products = [prod(power for index, power in enumerate(powers) if mask & (1 << index))
                    for mask in range(1 << 5)]
        for pattern in FIVE_PRIME_PATTERNS:
            yield [products[mask] for mask in pattern]


@cache
def forced_patterns(powers):
    period = prod(powers)
    return [
        (period, union_terms(divisors),
         [(power, union_terms([lcm(divisor, power) for divisor in divisors])) for power in powers])
        for divisors in forced_divisors(powers)
    ]


def prime_power_levels(parts):
    levels = []
    for largest_power, prime in parts:
        choices = []
        power = largest_power
        while power > 1:
            choices.append(power)
            power //= prime
        levels.append(choices)
    return levels


def count_lower_bound(terms, period, length):
    complete_blocks = length // period * sum(c * (period // d) for d, c in terms)
    inclusion_exclusion = sum(
        c * (length // d if c > 0 else (length + d - 1) // d) for d, c in terms
    )
    return max(complete_blocks, inclusion_exclusion)


def maximum_allowed_gap(modulus, parts):
    repair_gap = min(
        max(divisor, (modulus // divisor + 1) // 2)
        for divisor in range(1, isqrt(modulus) + 1)
        if modulus % divisor == 0 and gcd(divisor, modulus // divisor) == 1
    )
    if len(parts) == 3:
        repair_gap = min(repair_gap, (parts[0][0] * parts[1][0] + 1) // 2)
    return repair_gap - 1


def admits_deletion_pattern(patterns, length, size_bound, degrees):
    for alternatives in patterns:
        for period, union, by_power in alternatives:
            if all(degrees[power] > count_lower_bound(terms, period, length) for power, terms in by_power):
                if count_lower_bound(union, period, length) <= 2 * size_bound - 2:
                    return True
    return False


def surviving_maxima(candidates, left, right):
    while len(candidates) > 1:
        has_top = any(
            candidate.value >= left and candidate.value - previous.value <= candidate.max_gap
            for previous, candidate in zip(candidates, candidates[1:])
        )
        if not has_top or all(candidate.prime_count == 3 for candidate in candidates):
            return []
        degrees = Counter(power for candidate in candidates for power in candidate.powers)
        size_bound = min(len(candidates), (right - 1) // 2)
        reduced = [
            candidate for candidate in candidates
            if admits_deletion_pattern(candidate.patterns, left, size_bound, degrees)
        ]
        if len(reduced) == len(candidates):
            if left == right:
                return [left]
            middle = (left + right) // 2
            lower_half = [candidate for candidate in candidates if candidate.value <= middle]
            return surviving_maxima(lower_half, left, middle) + surviving_maxima(candidates, middle + 1, right)
        candidates = reduced
    return []


def build_candidates(maximum):
    moduli = []
    for value in range(2, maximum + 1):
        parts = prime_power_components(value)
        if len(parts) < 3:
            continue
        levels = prime_power_levels(parts)
        patterns = [
            forced_patterns(tuple(sorted(choices)))
            for size in range(3, len(levels) + 1)
            for chosen_levels in combinations(levels, size)
            for choices in product(*chosen_levels)
        ]
        all_powers = [power for choices in levels for power in choices]
        moduli.append(Candidate(value, len(parts), all_powers, patterns, maximum_allowed_gap(value, parts)))

    return moduli


def sieve(maximum):
    moduli = build_candidates(maximum)
    survivors = []
    for left in range(210, maximum + 1, 128):
        right = min(maximum, left + 127)
        candidates = [candidate for candidate in moduli if candidate.value <= right]
        survivors.extend(surviving_maxima(candidates, left, right))
    return len(moduli), survivors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maximum", nargs="?", default=5306, type=int)
    args = parser.parse_args()
    if not 2 <= args.maximum < 30030:
        parser.error("maximum must be in [2, 30029]")
    count, survivors = sieve(args.maximum)
    print(f"eligible moduli: {count}")
    print(f"five-prime saturation patterns: {len(FIVE_PRIME_PATTERNS)}")
    print(f"surviving maxima through {args.maximum}: {len(survivors)}")
    print(f"first survivors: {survivors[:10]}")
    if args.maximum <= 5306:
        assert not survivors


if __name__ == "__main__":
    main()
