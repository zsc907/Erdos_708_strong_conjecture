"""Check three arithmetic examples for fixed unit alignments and exchanges."""

from itertools import combinations, permutations, product
from math import gcd, prod


P_TICKET = -1
Q_TICKET = -2


def valuation(value, prime):
    exponent = 0
    while value % prime == 0:
        value //= prime
        exponent += 1
    return exponent


def interval_vectors(start, length, primes):
    return [tuple(valuation(start + x, p) for p in primes) for x in range(length)]


def totals(vectors, positions):
    positions = tuple(positions)
    return tuple(sum(vectors[x][j] for x in positions) for j in range(len(vectors[0])))


def deficit(have, want):
    return tuple(max(t - h, 0) for h, t in zip(have, want))


def one_short(target, label):
    return tuple(value - (i == label) for i, value in enumerate(target))


def minimum_size(vectors, target):
    """Dynamic program for capped valuation vectors, with each position used once."""
    states = {(0,) * len(target): 0}
    for values in vectors:
        if not any(values):
            continue
        updated = states.copy()
        for reached, count in states.items():
            after = tuple(min(t, h + v) for t, h, v in zip(target, reached, values))
            if count + 1 < updated.get(after, len(vectors) + 1):
                updated[after] = count + 1
        states = updated
    return states[target]


def allocations(side, vectors, target, missing, ticket):
    options = []
    for label, value in enumerate(target):
        slots = [x for x in side for _ in range(vectors[x][label])]
        required = value - (label == missing)
        options.append(tuple(sorted(set(combinations(slots, required)))))
    for columns in product(*options):
        yield tuple(column + (ticket,) if i == missing else column
                    for i, column in enumerate(columns))


def fixed_alignments(left, right, vectors, target):
    """Each pairing within a label is fixed before testing the position graph."""
    left_allocations = tuple(allocations(left, vectors, target, 0, P_TICKET))
    right_allocations = tuple(allocations(right, vectors, target, 1, Q_TICKET))
    for left_columns, right_columns in product(left_allocations, right_allocations):
        orders = [tuple(permutations(column)) for column in right_columns]
        for right_order in product(*orders):
            yield {(x, y) for left_column, right_column in zip(left_columns, right_order)
                   for x, y in zip(left_column, right_column)}


def perfect_matchings(left, right, edges):
    return [order for order in permutations(right)
            if all(edge in edges for edge in zip(left, order))]


def verify_alignments(start, vectors, target, left, right, common, coprime=False):
    assert len(left) == len(right)
    assert len(set(common + left + right)) == len(common + left + right)
    assert deficit(totals(vectors, common + left), target) == (1, 0) + (0,) * (len(target) - 2)
    assert deficit(totals(vectors, common + right), target) == (0, 1) + (0,) * (len(target) - 2)
    assert minimum_size(vectors, target) == len(common + left) + 1
    assert all(minimum_size(vectors, one_short(target, label)) == len(common + left)
               for label in (0, 1))
    residual = deficit(totals(vectors, common), target)
    available = set(range(len(vectors))) - set(common)
    pq_positions = {x for x in available if vectors[x][0] and vectors[x][1]}
    left_plus, right_plus = left + (P_TICKET,), right + (Q_TICKET,)
    alignment_count = real_count = augmented_count = cuts = unmatched_checks = 0
    kernels = set()

    for edges in fixed_alignments(left, right, vectors, residual):
        alignment_count += 1
        augmented = perfect_matchings(left_plus, right_plus, edges)
        assert augmented
        augmented_count += len(augmented)
        real = perfect_matchings(left, right, edges)
        real_count += bool(real)
        if coprime:
            for pair in augmented:
                x, y = left_plus[pair.index(Q_TICKET)], pair[-1]
                assert x in left and y in right
                assert vectors[x][1] and vectors[y][0]
                assert gcd(start + x, start + y) == 1
                unmatched_checks += 1

        bad_cut = False
        for size in range(1, len(left) + 1):
            for subset in combinations(left, size):
                neighbours = {y for x, y in edges if x in subset and y in right}
                if len(neighbours) >= size:
                    continue
                bad_cut = True
                cuts += 1
                kernel = frozenset(common) | (set(left) - set(subset)) | neighbours
                kernels.add(kernel)
                assert len(kernel) == len(common + left) - 1
                assert deficit(totals(vectors, kernel), target) == (1, 1) + (0,) * (len(target) - 2)
                assert pq_positions <= kernel
                outside = set(range(len(vectors))) - kernel
                p_positions = {x for x in outside if vectors[x][0]}
                q_positions = {x for x in outside if vectors[x][1]}
                assert p_positions and q_positions and p_positions.isdisjoint(q_positions)
                by_p = kernel | {min(p_positions)}
                by_q = kernel | {min(q_positions)}
                assert deficit(totals(vectors, by_p), target) == (0, 1) + (0,) * (len(target) - 2)
                assert deficit(totals(vectors, by_q), target) == (1, 0) + (0,) * (len(target) - 2)
                assert len(by_p & by_q) == len(kernel)
        assert bad_cut == (not real)

    print(f"M={len(vectors)}: minimum full cover {len(common + left) + 1}; "
          f"{alignment_count} fixed unit alignments, {augmented_count} augmented perfect matchings, "
          f"{real_count} alignments with a real perfect matching.")
    print(f"Real Hall-deficient cuts: {cuts}; distinct kernels: {len(kernels)}; "
          f"pq-multiple offsets outside K: {sorted(pq_positions)}.")
    if coprime:
        print(f"Checked gcd=1 for the unmatched endpoints in all {unmatched_checks} augmented matchings.")
    return alignment_count, real_count, augmented_count, cuts, kernels, unmatched_checks


def verify_small_alignments():
    start = 229_020_363
    primes = (11, 13, 19, 29, 17, 23)
    values = interval_vectors(start, 68, primes)
    assert all(max(value) <= 1 for value in values)
    assert [x for x, value in enumerate(values) if value[0] and value[1]] == [0]
    stats = verify_alignments(start, values, (2, 2, 1, 1, 1, 1),
                              (0, 67, 13, 3), (33, 44, 32, 26), ())
    assert stats == (4, 2, 4, 2, {frozenset((0, 32, 67))}, 0)

    # The label 137 exceeds M=131. It pads the local example by one private
    # common position; it is not a prime demand from an original modulus <= M.
    start = 13_555_023_917_699_605
    primes = (19, 17, 23, 29, 31, 43, 137)
    values = interval_vectors(start, 131, primes)
    assert all(max(value) <= 1 for value in values)
    assert values[0] == (0, 0, 0, 0, 0, 0, 1)
    assert all(value[-1] == 0 for value in values[1:])
    assert minimum_size([value[:-1] for value in values[1:]], (1,) * 6) == 4
    for x in (38, 72):
        for y in (1, 39):
            assert gcd(start + x, start + y) == 1
    stats = verify_alignments(start, values, (1,) * 7,
                              (38, 72, 125), (1, 39, 130), (0,), coprime=True)
    assert stats == (4, 0, 4, 4, {frozenset((0, 125, 130))}, 4)
    print("M=131 is a local example: without label 137 and its common slot, the residual minimum is 4.")


def verify_all_single_exchanges():
    start, length = 1_542_641_037_440, 256
    rows = (64, 128, 131, 136, 137, 152, 184, 232, 256)
    primes = (2, 17, 19, 23, 29, 131, 137)
    target = tuple(sum(valuation(a, p) for a in rows) for p in primes)
    values = interval_vectors(start, length, primes)
    left = (6, 143, 140, 220)
    right = (2, 133, 108, 124)
    common = (4, 12, 20, 28, 36, 44, 52, 60, 68, 76, 84, 92, 100, 116)
    assert all(max(v[1:]) <= 1 for v in values)
    assert len(set(common + left + right)) == len(common + left + right)
    assert len(left + common) == len(right + common) == 2 * len(rows)
    checked = tests = transfer_positions = with_transfer = 0
    for side, missing, surplus in ((left, 5, 6), (right, 6, 5)):
        cover = set(common + side)
        have = totals(values, cover)
        assert deficit(have, target) == tuple(int(i == missing) for i in range(len(primes)))
        assert have[surplus] == target[surplus] + 1
        outside = set(range(length)) - cover
        b = sum(values[x][missing] > 0 for x in cover)
        for x in cover:
            held = tuple(h - v for h, v in zip(have, values[x]))
            need = deficit(held, target)
            recovery = prod(p**e for p, e in zip(primes, need))
            assert recovery * (b + 1) > length
            for y in outside:
                assert any(v < e for v, e in zip(values[y], need))
                checked += 1
            for label, p in enumerate(primes):
                if label == missing or need[label] == 0:
                    continue
                transfer_target = one_short(target, label)
                transfer_need = deficit(held, transfer_target)
                direct = {y for y in outside if all(v >= e for v, e in zip(values[y], transfer_need))}
                divisible = {y for y in outside if (start + y) % (recovery // p) == 0}
                assert direct == divisible
                if not direct:
                    assert (recovery // p) * (b + 1) > length
                tests += 1
                transfer_positions += len(outside)
                with_transfer += bool(direct)
    assert (checked, tests, transfer_positions, with_transfer) == (8568, 42, 9996, 34)

    # Tight guard labels force all four distinct difference pairs, including
    # under fractional pairing, and their common 2-supply is insufficient.
    forced = []
    for j in range(1, 5):
        x, = (x for x in left if values[x][j])
        y, = (y for y in right if values[y][j])
        forced.append((x, y))
    assert set(x for x, _ in forced) == set(left)
    assert set(y for _, y in forced) == set(right)
    common_two = totals(values, common)[0] + sum(min(values[x][0], values[y][0]) for x, y in forced)
    assert common_two == 30 < target[0] == 33
    repaired = (set(common + left) - {140, 4}) | {2, 0}
    assert len(repaired) == len(common + left)
    assert not any(deficit(totals(values, repaired), target))
    print(f"M=256: {checked} failed full single exchanges; {tests} single-prime transfer tests "
          f"over {transfer_positions} candidates, {with_transfer} with an outside receiver "
          f"and {tests - with_transfer} without one.")
    print("All four guard pairs are forced, with common 2-supply 30 < 33; two exchanges repair the cover.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    verify_small_alignments()
    verify_all_single_exchanges()
