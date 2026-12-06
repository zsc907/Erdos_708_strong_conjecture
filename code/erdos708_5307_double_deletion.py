"""Exact footprint sieve and simultaneous two-deletion phase check at 5307."""

import argparse
from bisect import bisect_right
from collections import Counter
from functools import cache
from itertools import combinations
from math import gcd, lcm
from pathlib import Path
from runpy import run_path


SIEVE = run_path(str(Path(__file__).with_name("erdos708_global_small_maximum.py")))
MAXIMUM = 5307
SECOND = 5304
REMAINDER_LENGTH = 5301


@cache
def occupied_residues(period, terms):
    counts = [0] * period
    for divisor, coefficient in terms:
        for residue in range(0, period, divisor):
            counts[residue] += coefficient
    return tuple(residue for residue, count in enumerate(counts) if count)


def exact_count_minimum(period, terms, length):
    occupied = occupied_residues(period, tuple(sorted(terms)))
    blocks, remainder = divmod(length, period)
    if not remainder or not occupied:
        return blocks * len(occupied)
    doubled = (*occupied, *(residue + period for residue in occupied))
    tail = min(
        bisect_right(doubled, residue + remainder) - index - 1
        for index, residue in enumerate(occupied)
    )
    return blocks * len(occupied) + tail


def coarse_core(candidates, maximum):
    while candidates:
        degrees = Counter(power for item in candidates for power in item.powers)
        size_bound = min(len(candidates), (maximum - 1) // 2)
        reduced = [
            item for item in candidates
            if SIEVE["admits_deletion_pattern"](item.patterns, maximum, size_bound, degrees)
        ]
        if len(reduced) == len(candidates):
            return candidates
        candidates = reduced
    return []


def exact_core(candidates, maximum):
    @cache
    def minimum(period, sorted_terms):
        return exact_count_minimum(period, sorted_terms, maximum)

    def can_saturate(item, degrees, budget):
        for batch in item.patterns:
            for period, union, by_power in batch:
                if all(degrees[power] > minimum(period, tuple(sorted(terms))) for power, terms in by_power):
                    if minimum(period, tuple(sorted(union))) <= budget:
                        return True
        return False

    rounds = []
    while candidates and candidates[-1].value == maximum:
        degrees = Counter(power for item in candidates for power in item.powers)
        size_bound = min(len(candidates), (maximum - 1) // 2)
        reduced = [item for item in candidates if can_saturate(item, degrees, 2 * size_bound - 2)]
        rounds.append((len(candidates), len(reduced), degrees[61]))
        if len(reduced) == len(candidates):
            break
        candidates = reduced
    return candidates, rounds


def tail_profiles(period, powers, offsets, common, require_single_deletion=False):
    profiles = [Counter() for _ in range(common)]
    first_gap = MAXIMUM - SECOND
    for start in range(period):
        masks = tuple(sum(bit for power, bit in powers if (start + offset) % power == 0) for offset in offsets)
        if require_single_deletion and any(mask.bit_count() >= 2 for mask in (*masks[:first_gap], *masks[-first_gap:])):
            continue
        profiles[start % common][masks] += 1
    return profiles


def full_repair_savings(masks):
    # Bit 0 is shared by the two moduli and requires two distinct positions.
    unique = 0
    common = 0
    for mask in masks:
        unique |= mask & ~1
        common += bool(mask & 1)
    return unique.bit_count() + min(2, common) - len(masks)


def simultaneous_tail_check():
    gap = MAXIMUM - REMAINDER_LENGTH
    offsets = (*range(gap), *range(REMAINDER_LENGTH, MAXIMUM))
    first_levels = ((3, 1), (29, 2), (61, 4))
    second_levels = ((3, 1), (8, 8), (13, 16), (17, 32))
    second_mask = sum(bit for _, bit in second_levels)
    gcd_top = gcd(MAXIMUM, SECOND)
    a_profiles = tail_profiles(MAXIMUM, first_levels, offsets, gcd_top, True)
    b_profiles = tail_profiles(SECOND, second_levels, offsets, gcd_top)

    @cache
    def repair_type(masks):
        if any((mask & second_mask) == second_mask for mask in masks):
            return "full second modulus"
        for left in range(gap + 1):
            outside = [mask for mask in (*masks[:left], *masks[gap + left:]) if mask]
            for size in range(1, min(4, len(outside)) + 1):
                if any(full_repair_savings(selection) >= 3 for selection in combinations(outside, size)):
                    return "mixed repair"
        return "survives"

    phases = Counter()
    for first, second in zip(a_profiles, b_profiles):
        for mask_a, count_a in first.items():
            for mask_b, count_b in second.items():
                merged = tuple(a | b for a, b in zip(mask_a, mask_b))
                effective = tuple(mask if mask.bit_count() >= 2 else 0 for mask in merged)
                phases[repair_type(effective)] += count_a * count_b
    return lcm(MAXIMUM, SECOND), phases


def check_common_cover_obstruction():
    distinguished = (3, 13, 17, 29, 61)
    interval = range(4, 5311)
    inner = range(7, 5308)
    forced = {x for x in interval if sum(x % prime == 0 for prime in distinguished) >= 2}
    assert forced <= set(inner)
    split_moduli = {3, 24, 13, 17, 29, 61}
    moduli = forced | split_moduli
    eligible_padding = [x for x in inner if x % 2 and all(x % prime for prime in distinguished)]
    cover = forced | set(eligible_padding[:len(forced) + 8])
    reduced = moduli - {MAXIMUM, SECOND}

    powers = SIEVE["prime_power_components"]
    levels = SIEVE["prime_power_levels"]

    def counts(values):
        return Counter(power for value in values for choices in levels(powers(value)) for power in choices)

    assert (len(forced), len(moduli), len(cover), max(moduli)) == (354, 360, 716, MAXIMUM)
    assert counts(reduced) == counts(forced)
    assert not (counts(reduced) - counts(cover))
    assert counts(moduli) - counts(cover) == Counter({3: 2, 2: 1, 4: 1, 8: 1, 13: 1, 17: 1, 29: 1, 61: 1})
    repair = {6, 24, 13, 17, 29, 61}
    assert len(repair) == 6 and repair.isdisjoint(cover) and repair <= set(interval)
    assert not (counts(moduli) - counts(cover | repair))
    full_cover = (moduli - {3}) | {6}
    assert full_cover <= set(interval) and not (counts(moduli) - counts(full_cover))
    print("Common-cover obstruction: n=360, |B|=716, minimum of six fresh positions.")


def check_exact_range(limit):
    _, maxima = SIEVE["sieve"](limit)
    candidates = SIEVE["build_candidates"](limit)
    checked = 0
    for maximum in maxima:
        core = coarse_core([item for item in candidates if item.value <= maximum], maximum)
        remaining, _ = exact_core(core, maximum)
        if remaining and remaining[-1].value == maximum:
            print(f"First exact-sieve survivor: {maximum}; certified through {maximum - 1}.")
            return
        checked += 1
    print(f"Exact sieve ruled out all {checked} coarse maxima through {limit}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, help="extend the exact sieve through this maximum")
    args = parser.parse_args()
    if args.through is not None and not MAXIMUM <= args.through < 30030:
        parser.error("--through must be in [5307, 30029]")

    candidates = coarse_core(SIEVE["build_candidates"](MAXIMUM), MAXIMUM)
    assert len(candidates) == 1122
    assert [item.value for item in candidates[-3:]] == [REMAINDER_LENGTH, SECOND, MAXIMUM]
    top_pattern = candidates[-1].patterns[0][0]
    required = {power: 1 + exact_count_minimum(top_pattern[0], terms, MAXIMUM) for power, terms in top_pattern[2]}
    remaining, rounds = exact_core(candidates, MAXIMUM)
    assert not remaining or remaining[-1].value < MAXIMUM
    assert required[61] == 32 and rounds[-1][2] == 23
    print(f"Exact single-deletion rounds (in, out, available degree at 61): {rounds}")
    print(f"Top modulus minimum required degrees: {required}")

    period, phases = simultaneous_tail_check()
    assert period == 9382776
    assert sum(phases.values()) == 8428056
    assert phases["full second modulus"] == 14301
    assert phases["mixed repair"] == 196380
    print(f"Phase period: {period}; phases passing first-modulus endpoint condition: {sum(phases.values())}")
    print(f"Shared double-deletion phase check: {dict(phases)}")
    check_common_cover_obstruction()
    if args.through is not None:
        check_exact_range(args.through)


if __name__ == "__main__":
    main()
