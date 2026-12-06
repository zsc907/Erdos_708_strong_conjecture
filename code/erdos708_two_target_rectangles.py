"""Check the two-column rectangle formula, discrete dual, and transfer bounds."""

from itertools import combinations, combinations_with_replacement, permutations, product


def divisible_mask(start, length, modulus):
    return sum(1 << offset for offset in range(length) if (start + offset) % modulus == 0)


def prime_powers(start, length, prime):
    powers = []
    power = prime
    while divisible_mask(start, length, power):
        powers.append(power)
        power *= prime
    return (*powers, None)


def layer_masks(start, length, powers):
    return tuple(divisible_mask(start, length, power) if power else 0 for power in powers)


def layer_quotas(layers):
    spaces = (range(layer.bit_count() + 1) for layer in layers)
    return [demand for demand in product(*spaces) if all(a >= b for a, b in zip(demand, demand[1:]))]


def minimum_supersets(length, left_counts, right_counts, left_demand, right_demand):
    """Enumerate every final subset, then take the minimum over supersets of each T."""
    sizes = [
        mask.bit_count()
        if all(v >= d for v, d in zip(left_counts[mask], left_demand))
        and all(v >= d for v, d in zip(right_counts[mask], right_demand))
        else length + 1
        for mask in range(1 << length)
    ]
    for bit_index in range(length):
        bit = 1 << bit_index
        for mask in range(1 << length):
            if not mask & bit:
                sizes[mask] = min(sizes[mask], sizes[mask | bit])
    return sizes


def budget_mask(minimum, length):
    return ((1 << (length + 1)) - 1) ^ ((1 << max(0, minimum)) - 1)


def verify_rectangles():
    scenarios = demand_cases = subset_cases = budget_cases = rising_cases = 0
    for length, start, (p, q) in product(range(1, 9), range(1, 25), combinations((2, 3, 5), 2)):
        scenarios += 1
        left = layer_masks(start, length, prime_powers(start, length, p))
        right = layer_masks(start, length, prime_powers(start, length, q))
        masks = range(1 << length)
        left_counts = [tuple((t & layer).bit_count() for layer in left) for t in masks]
        right_counts = [tuple((t & layer).bit_count() for layer in right) for t in masks]
        rectangles = [(a | b, (a & b).bit_count()) for a, b in product(left, right)]
        budgets = {bound: budget_mask(bound, length) for bound in range(-length, length + 1)}
        for d, e in product(layer_quotas(left), layer_quotas(right)):
            demand_cases += 1
            direct = minimum_supersets(length, left_counts, right_counts, d, e)
            bounds = [(union, a + b - common) for (union, common), (a, b) in
                      zip(rectangles, product(d, e))]
            for t in masks:
                cuts = [bound + (t & ~union).bit_count() for union, bound in bounds]
                allowed = budgets[0]
                for cut in cuts:
                    allowed &= budgets[cut]
                assert max(cuts) == direct[t] and allowed == budgets[direct[t]], (start, length, p, q, d, e, t)
                residuals = (tuple(max(0, goal - have) for goal, have in zip(d, left_counts[t])),
                             tuple(max(0, goal - have) for goal, have in zip(e, right_counts[t])))
                rising_cases += any(a < b for row in residuals for a, b in zip(row, row[1:]))
                subset_cases += 1
                budget_cases += length + 1
    print(f'Rectangles: {scenarios} interval/prime cases, {demand_cases} quota cases, '
          f'{subset_cases} retained subsets, {budget_cases} budgets, {rising_cases} rising residuals.')


def subset_sums(weights):
    sums = [0]
    for weight in weights:
        sums += [value + weight for value in sums]
    return sums


def position_weights(left, right, a, b, length):
    return [sum((left[i] >> pos) & 1 for i in a) + sum((right[j] >> pos) & 1 for j in b)
            for pos in range(length)]


def verify_discrete_dual():
    scenarios = [
        (1, 5, 2, 3), (5, 8, 2, 3), (13, 8, 2, 3), (21, 8, 2, 3),
        (20, 9, 2, 3), (63, 9, 2, 3), (21, 7, 2, 5),
    ]
    marginals = couplings = scores = comparisons = transfers = 0
    point_extrema = [0, 0]
    both_extrema = [0, 0]
    for start, length, p, q in scenarios:
        lp, rp = prime_powers(start, length, p), prime_powers(start, length, q)
        left, right = layer_masks(start, length, lp), layer_masks(start, length, rp)
        base_left, base_right = layer_masks(1, length, lp), layer_masks(1, length, rp)
        masks = range(1 << length)
        # Positive, possibly asymmetric quota vectors from actual positions.
        source = divisible_mask(start, length, 2) | divisible_mask(start, length, 7)
        d = tuple((source & mask).bit_count() for mask in left)
        e = tuple((source & mask).bit_count() for mask in right)
        cut_scores = {(i, j): [d[i] + e[j] - (a & b).bit_count() + (t & ~(a | b)).bit_count()
                               for t in masks]
                      for i, a in enumerate(left) for j, b in enumerate(right)}
        moduli = range(1, 2 * length + 1)
        transfer_masks = [(divisible_mask(start, length, h), divisible_mask(1, length, h)) for h in moduli]
        for denominator in (2, 3, 4):
            left_units = combinations_with_replacement(range(len(left)), denominator)
            right_units = list(combinations_with_replacement(range(len(right)), denominator))
            for a, b in product(left_units, right_units):
                marginals += 1
                reverse = tuple(zip(a, reversed(b)))
                weights = position_weights(left, right, a, b, length)
                base_weights = position_weights(base_left, base_right, a, b, length)
                both = tuple(max(0, weight - denominator) for weight in weights)
                neither = tuple(max(0, denominator - weight) for weight in weights)
                base_both = tuple(max(0, weight - denominator) for weight in base_weights)
                base_neither = tuple(max(0, denominator - weight) for weight in base_weights)

                for row, col, target_both, target_neither in (
                    (left, right, both, neither), (base_left, base_right, base_both, base_neither),
                ):
                    for pos in range(length):
                        bit = 1 << pos
                        assert sum(bool(row[i] & col[j] & bit) for i, j in reverse) == target_both[pos]
                        assert sum(not ((row[i] | col[j]) & bit) for i, j in reverse) == target_neither[pos]

                dual_offset = sum(d[i] for i in a) + sum(e[j] for j in b) - sum(both)
                reverse_values = [sum(cut_scores[pair][t] for pair in reverse) for t in masks]
                retained_costs = subset_sums(neither)
                assert all(reverse_values[t] == dual_offset + retained_costs[t] for t in masks)
                scores += len(masks)

                joint_tables = {tuple(sorted(zip(a, order))) for order in set(permutations(b))}
                for joint in joint_tables:
                    assert all(sum(cut_scores[pair][t] for pair in joint) <= reverse_values[t] for t in masks), joint
                    couplings += 1
                    comparisons += len(masks)

                for window, base in transfer_masks:
                    both_delta = sum(weight for pos, weight in enumerate(both) if window >> pos & 1)
                    both_delta -= sum(weight for pos, weight in enumerate(base_both) if base >> pos & 1)
                    point_delta = sum(weight for pos, weight in enumerate(neither) if window >> pos & 1)
                    point_delta -= sum(weight for pos, weight in enumerate(base_neither) if base >> pos & 1)
                    assert 0 <= both_delta <= denominator and -2 * denominator <= point_delta <= 2 * denominator
                    both_extrema[0] = min(both_extrema[0], 12 * both_delta // denominator)
                    both_extrema[1] = max(both_extrema[1], 12 * both_delta // denominator)
                    point_extrema[0] = min(point_extrema[0], 12 * point_delta // denominator)
                    point_extrema[1] = max(point_extrema[1], 12 * point_delta // denominator)
                    transfers += 1
    assert both_extrema == [0, 12] and point_extrema == [-24, 24]
    print(f'Dual: {len(scenarios)} interval/prime cases, {marginals} marginal pairs, {scores} reverse scores, '
          f'{couplings} couplings, {comparisons} comparisons, {transfers} transfers.')
    print(f'Transfer extrema (units of 1/12): both={tuple(both_extrema)}, neither={tuple(point_extrema)}.')


if __name__ == '__main__':
    verify_rectangles()
    verify_discrete_dual()
