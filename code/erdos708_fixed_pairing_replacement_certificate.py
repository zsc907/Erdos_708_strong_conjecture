"""Verify a fixed-pairing replacement obstruction and a direct repair."""

from itertools import permutations
from math import gcd, prod


ROWS = (8, 11, 13, 26, 37, 43, 90)
SHIFT = 578_081_504
LEFT = (169, 195, 208, 132, 220)
RIGHT = (133, 221, 156, 176, 143)
COMMON = (137, 139, 141, 145, 147, 149, 151, 153, 155)
PRIMES = (2, 3, 5, 11, 13, 37, 43)
PROTECTED = (2, 3, 5, 11, 13)
P, Q = 43, 37
INTERVAL = range(SHIFT + 132, SHIFT + 222)


def valuation(value, prime):
    exponent = 0
    while value % prime == 0:
        value //= prime
        exponent += 1
    return exponent


def valuation_totals(values, primes=PRIMES):
    values = tuple(values)
    return {p: sum(valuation(value, p) for value in values) for p in primes}


def dominates(have, need, primes=PRIMES):
    return all(have[p] >= need[p] for p in primes)


def paired_totals(common, pairs, primes=PRIMES):
    return valuation_totals(common + tuple(gcd(x, y) for x, y in pairs), primes)


def positive_weight_repairs(demand, common, left, right, orders, missing, good):
    """Check every positive-weight edge of an equal-weight mixture."""
    primes = tuple(demand)
    protected = tuple(p for p in primes if p not in (missing, good))
    mixture = [tuple((x, right[i]) for x, i in zip(left, order)) for order in orders]
    supplies = [paired_totals(common, pairing, primes) for pairing in mixture]
    old = valuation_totals(common + left, primes)
    assert old[missing] == demand[missing] - 1
    assert old[good] >= demand[good] + 1
    for p in protected:
        slack = old[p] - demand[p]
        loss = sum(max(0, valuation(x, p) - valuation(y, p))
                   for pairing in mixture for x, y in pairing)
        bad_edges = sum(valuation(x, p) - valuation(y, p) > slack
                        for pairing in mixture for x, y in pairing)
        assert loss == len(orders) * old[p] - sum(values[p] for values in supplies)
        assert bad_edges * (slack + 1) <= loss <= len(orders) * slack

    positive = []
    repaired = []
    old_cover = set(common + left)
    for pairing in mixture:
        for x, y in pairing:
            if valuation(y, missing) <= valuation(x, missing):
                continue
            positive.append((x, y))
            if dominates(valuation_totals((old_cover - {x}) | {y}, primes), demand, primes):
                repaired.append((x, y))
    assert repaired
    return positive, repaired


def certificate(demand, left, right, common, pairs, interval=INTERVAL,
                main_targets=(P, Q), shift=SHIFT):
    p, q = main_targets
    primes = tuple(demand)
    protected = tuple(r for r in primes if r not in main_targets)
    results = []
    for index, (x, y) in enumerate(pairs):
        if valuation(x, 2) == valuation(y, 2):
            continue
        swap_left = valuation(x, 2) < valuation(y, 2)
        low, high = (x, y) if swap_left else (y, x)
        side = left if swap_left else right
        good, missing = (q, p) if swap_left else (p, q)
        near_target = dict(demand)
        near_target[good] += 1
        near_target[missing] -= 1
        held = set(common + side) - {low}
        side_totals = valuation_totals(held, primes)
        reduced_pairs = pairs[:index] + pairs[index + 1:]
        pair_totals = paired_totals(common, reduced_pairs, primes)
        rho = {r: max(0, near_target[r] - side_totals[r]) for r in primes}
        sigma = {r: max(0, demand[r] - pair_totals[r]) if r in protected else 0
                 for r in primes}
        assert all(valuation(high, r) >= sigma[r] for r in primes)
        divisor = prod(r**max(rho[r], sigma[r]) for r in primes)
        divisible = [z for z in interval if z % divisor == 0]
        direct = []
        for z in interval:
            if z in held:
                continue
            new_pairs = reduced_pairs + ((high, z),)
            if (dominates(valuation_totals(held | {z}, primes), near_target, primes)
                    and dominates(paired_totals(common, new_pairs, primes), demand, protected)):
                direct.append(z)
        assert [z for z in divisible if z not in held] == direct == []
        results.append((low - shift, high - shift, divisor,
                        tuple(z - shift for z in divisible)))
    return results


def verify_binary_targets():
    left = tuple(SHIFT + x for x in LEFT)
    right = tuple(SHIFT + y for y in RIGHT)
    common = tuple(SHIFT + x for x in COMMON)
    assert len(set(left + right + common)) == len(left + right + common)
    assert all(x in INTERVAL for x in left + right + common)
    assert len(left + common) == len(right + common) == 2 * len(ROWS)
    assert all(x % (p * p) for x in INTERVAL for p in (11, 13, P, Q))
    demand = valuation_totals(ROWS)
    for side, missing, good in ((left, P, Q), (right, Q, P)):
        have = valuation_totals(common + side)
        assert have[missing] == demand[missing] - 1
        assert have[good] >= demand[good] + 1
        assert dominates(have, demand, PROTECTED)

    scores = [paired_totals(common, tuple(zip(left, order)))
              for order in permutations(right)]
    fully_paid_except_two = tuple(p for p in PROTECTED if p != 2)
    assert max(v[2] for v in scores
               if dominates(v, demand, fully_paid_except_two)) == demand[2] - 1
    order = (1, 4, 0, 3, 2)
    pairs = tuple((x, right[i]) for x, i in zip(left, order))
    fixed = paired_totals(common, pairs)
    assert dominates(fixed, demand, fully_paid_except_two)
    assert fixed[2] == demand[2] - 1
    results = certificate(demand, left, right, common, pairs)
    assert results == [(133, 208, 86, (176,)), (132, 176, 3256, ())]

    # The second exchange can give up the surplus Q unit and cover everything.
    repaired = (set(common + left) - {SHIFT + 132}) | {SHIFT + 176}
    assert len(repaired) == 2 * len(ROWS)
    assert dominates(valuation_totals(repaired), demand)
    assert valuation_totals(repaired)[Q] == demand[Q]

    # Another optimal pairing allows a swap that also keeps mutual surplus.
    identity = tuple(zip(left, right))
    assert paired_totals(common, identity)[2] == demand[2] - 1
    alternate = right[:-1] + (left[-1],)
    assert dominates(paired_totals(common, tuple(zip(left, alternate))),
                     demand, PROTECTED)
    alternate_totals = valuation_totals(common + alternate)
    assert alternate_totals[P] >= demand[P] + 1
    assert alternate_totals[Q] == demand[Q] - 1
    assert dominates(alternate_totals, demand, PROTECTED)

    three_positions = tuple(SHIFT + x for x in (156, 169, 176))
    assert dominates(valuation_totals(three_positions), demand)
    orders = ((0, 1, 2, 3, 4), (1, 4, 3, 0, 2))
    positive, direct = positive_weight_repairs(demand, common, left, right, orders, P, Q)
    assert positive == direct == [(SHIFT + x, SHIFT + y) for x, y in
                                  ((169, 133), (132, 176), (208, 176), (132, 133))]
    print("Verified all 120 bijections and both fixed-pairing obstruction tests.")
    for low, high, divisor, candidates in results:
        print(f"Offsets {low} -> {high}: D = {divisor}, divisible offsets = {candidates}.")
    print("The swap 132 -> 176 and a separate three-position cover pay every demand.")


def verify_one_square():
    rows = (8, 17, 43, 47, 94, 199, 286)
    start = 6_861_248_517
    interval = range(start, start + 286)
    p, q = 199, 17
    primes = (2, 11, 13, q, 43, 47, p)
    protected = (2, 11, 13, 43, 47)
    left = tuple(start + x for x in (188, 235, 282, 215, 172))
    right = tuple(start + y for y in (246, 47, 94, 43, 0))
    common = tuple(start + z for z in (2, 4, 6, 8, 10, 12, 14, 16, 20))
    assert len(set(left + right + common)) == len(left + right + common)
    assert all(x in interval for x in left + right + common)
    assert len(left + common) == len(right + common) == 2 * len(rows)
    assert all(x % (r * r) for x in interval for r in (43, 47, p))
    assert sum(x % q == 0 for x in interval) == q
    assert [x for x in interval if x % (q * q) == 0] == [start + 188]
    assert valuation(start + 188, q) == 2

    demand = valuation_totals(rows, primes)
    for side, missing, good in ((left, p, q), (right, q, p)):
        have = valuation_totals(common + side, primes)
        assert have[missing] == demand[missing] - 1
        assert have[good] == demand[good] + 1
        assert dominates(have, demand, protected)

    scores = [paired_totals(common, tuple(zip(left, order)), primes)
              for order in permutations(right)]
    other_protected = tuple(r for r in protected if r != 2)
    assert max(v[2] for v in scores
               if dominates(v, demand, other_protected)) == demand[2] - 1
    order = (1, 3, 2, 0, 4)
    pairs = tuple((x, right[i]) for x, i in zip(left, order))
    fixed = paired_totals(common, pairs, primes)
    assert dominates(fixed, demand, other_protected)
    assert fixed[2] == demand[2] - 1
    results = certificate(demand, left, right, common, pairs, interval, (p, q), start)
    assert results == [(188, 47, 27_166, ()), (246, 215, 398, (47,))]

    fractional_orders = ((0, 1, 2, 3, 4), (2, 3, 4, 1, 0))
    supplies = [paired_totals(common, tuple((x, right[i]) for x, i in zip(left, pi)),
                              primes) for pi in fractional_orders]
    assert all(supplies[0][r] + supplies[1][r] >= 2 * demand[r] for r in protected)
    inverse_orders = [tuple(pi.index(i) for i in range(len(pi))) for pi in fractional_orders]
    positive, direct = positive_weight_repairs(demand, common, right, left, inverse_orders, q, p)
    assert positive == direct == [(start + y, start + 188) for y in (246, 94)]

    # Neither direction of any paired exchange covers every demand.
    for x, y in pairs:
        for side, removed, added in ((left, x, y), (right, y, x)):
            changed = (set(common + side) - {removed}) | {added}
            assert not dominates(valuation_totals(changed, primes), demand, primes)

    for side, low, high in ((left, 215, 47), (right, 246, 188)):
        repaired = (set(common + side) - {start + low}) | {start + high}
        assert dominates(valuation_totals(repaired, primes), demand, primes)
    print("With one exceptional square, all paired exchanges in both directions fail.")
    for low, high, divisor, candidates in results:
        print(f"Offsets {low} -> {high}: D = {divisor}, divisible offsets = {candidates}.")
    print("The cross-pair exchanges 215 -> 47 and 246 -> 188 pay every demand.")


def verify_no_fractional_witness():
    rows = (64, 128, 131, 136, 137, 152, 184, 232, 256)
    start = 1_542_641_037_440
    interval = range(start, start + max(rows))
    p, q = 131, 137
    guards = (17, 19, 23, 29)
    primes = (2, *guards, p, q)
    left = tuple(start + x for x in (6, 143, 140, 220))
    right = tuple(start + y for y in (2, 133, 108, 124))
    common = tuple(start + z for z in (4, 12, 20, 28, 36, 44, 52, 60, 68, 76,
                                       84, 92, 100, 116))
    assert len(set(left + right + common)) == len(left + right + common)
    assert all(x in interval for x in left + right + common)
    assert len(left + common) == len(right + common) == 2 * len(rows)
    assert all(x % (r * r) for x in interval for r in (*guards, p, q))

    demand = valuation_totals(rows, primes)
    vectors = {x: valuation_totals((x,), primes) for x in interval}
    checked = 0
    for side, missing, good in ((left, p, q), (right, q, p)):
        cover = set(common + side)
        have = valuation_totals(cover, primes)
        assert have[missing] == demand[missing] - 1
        assert have[good] == demand[good] + 1
        assert dominates(have, demand, (2, *guards))
        for x in cover:
            for y in set(interval) - cover:
                assert any(have[r] - vectors[x][r] + vectors[y][r] < demand[r]
                           for r in primes)
                checked += 1
    assert checked == 8568

    # All four guard labels are tight and force four distinct pairs even fractionally.
    assert all(x % r for x in common for r in guards)
    forced = []
    for r in guards:
        xl, = (x for x in left if x % r == 0)
        yr, = (y for y in right if y % r == 0)
        forced.append((xl, yr))
    assert set(x for x, _ in forced) == set(left)
    assert set(y for _, y in forced) == set(right)
    assert paired_totals(common, tuple(forced), primes)[2] == 30 < demand[2]

    repaired = (set(common + left) - {start + 140, start + 4}) | {start + 2, start}
    assert len(repaired) == 2 * len(rows)
    assert dominates(valuation_totals(repaired, primes), demand, primes)
    print(f"Verified {checked} full-interval single-exchange failures without a fractional witness.")
    print("The two exchanges 140 -> 2 and 4 -> 0 together pay every demand.")


if __name__ == "__main__":
    verify_binary_targets()
    verify_one_square()
    verify_no_fractional_witness()
