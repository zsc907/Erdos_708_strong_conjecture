"""Exact common s-adic supply at every quota of pairs divisible by r."""

from itertools import combinations_with_replacement, permutations
from math import gcd


def supply_curve(left, right):
    """An item (height, eligible) records its s-valuation and r-divisibility."""
    assert len(left) == len(right)
    highest = max((h for h, _ in (*left, *right)), default=0)
    source, sink = highest + 1, highest + 2
    residual = [[] for _ in range(sink + 1)]

    def arc(a, b, capacity, fee):
        if capacity:
            edge = [b, capacity, fee, len(residual[b])]
            reverse = [a, 0, -fee, len(residual[a])]
            residual[a].append(edge)
            residual[b].append(reverse)

    quota = min(sum(flag for _, flag in side) for side in (left, right))
    base_supply = 0
    for j in range(highest + 1):
        arc(source, j, sum(h == j and flag for h, flag in left), 0)
        arc(j, sink, sum(h == j and flag for h, flag in right), 0)
        if j == 0:
            continue
        x = sum(h >= j for h, _ in left)
        y = sum(h >= j for h, _ in right)
        base_supply += min(x, y)
        arc(j, j - 1, max(0, x - y), 0)
        arc(j - 1, j, max(0, y - x), 0)
        arc(j, j - 1, quota, 1)
        arc(j - 1, j, quota, 1)

    curve = [base_supply]
    for _ in range(quota):
        # Unit augmentation gives the optimum at every integer quota.
        dist = [float("inf")] * len(residual)
        parent = [None] * len(residual)
        dist[source] = 0
        for _ in range(len(residual) - 1):
            changed = False
            for a, outgoing in enumerate(residual):
                for i, (b, cap, fee, _) in enumerate(outgoing):
                    if cap and dist[a] + fee < dist[b]:
                        dist[b] = dist[a] + fee
                        parent[b] = (a, i)
                        changed = True
            if not changed:
                break
        assert parent[sink] is not None
        b = sink
        while b != source:
            a, i = parent[b]
            edge = residual[a][i]
            edge[1] -= 1
            residual[b][edge[3]][1] += 1
            b = a
        curve.append(curve[-1] - dist[sink])
    return curve


def brute_curve(left, right):
    quota = min(sum(flag for _, flag in side) for side in (left, right))
    by_count = [-1] * (quota + 1)
    for order in set(permutations(right)):
        shared = sum(a[1] and b[1] for a, b in zip(left, order))
        score = sum(min(a[0], b[0]) for a, b in zip(left, order))
        by_count[shared] = max(by_count[shared], score)
    for j in reversed(range(quota)):
        by_count[j] = max(by_count[j], by_count[j + 1])
    return by_count


def verify_three_prime_example(left, right, primes, witness_orders):
    def score(order):
        totals = [0] * len(primes)
        for x, index in zip(left, order):
            common = gcd(x, right[index])
            for i, p in enumerate(primes):
                while common % p == 0:
                    totals[i] += 1
                    common //= p
        return tuple(totals)

    assert len(set(left + right)) == 2 * len(left)
    length = max(left + right) - min(left + right) + 1
    assert all(p * p > length for p in primes[1:])
    assert [score(order) for order in witness_orders] == [(4, 2, 2), (6, 2, 0)]
    scores = [score(order) for order in permutations(range(len(left)))]
    assert max(s for s, r, t in scores if r >= 2 and t >= 1) == 4
    assert max(map(sum, scores)) == 8
    return {(r, t): max(s for s, u, v in scores if (u, v) == (r, t))
            for _, r, t in scores}


def prime_totals(values, primes):
    totals = []
    for p in primes:
        count = 0
        for value in values:
            while value % p == 0:
                count += 1
                value //= p
        totals.append(count)
    return tuple(totals)


def verify_near_covers():
    shift = 39234624
    primes = (2, 3, 5, 11, 13, 17, 23)
    rows = (8, 11, 13, 17, 23, 26, 90)
    common = (137, 139, 141, 145, 147, 149, 151, 153, 155)
    left = (169, 195, 208, 132, 220)
    right = (133, 221, 156, 176, 143)
    alternate = right[:-1] + (142,)
    target = prime_totals(rows, primes)
    assert target == (5, 2, 1, 1, 2, 1, 1)
    assert len(set(common + left)) == len(set(common + right)) == 2 * len(rows)
    for points, expected in [(common, (0, 4, 3, 0, 0, 0, 0)),
                             (left, (8, 2, 0, 2, 3, 2, 0)),
                             (right, (6, 8, 4, 2, 3, 0, 2))]:
        assert prime_totals([shift + x for x in points], primes) == expected
    for p in (11, 13, 17, 23):
        assert all((x + shift) % (p * p) for x in range(132, 222))
    verify_three_prime_example(tuple(shift + x for x in left),
                               tuple(shift + y for y in right), (2, 13, 11),
                               [(0, 1, 2, 3, 4), (1, 4, 3, 0, 2)])
    gcds = [gcd(x + shift, y + shift) for x, y in zip(left, alternate)]
    assert prime_totals(gcds, (2, 13, 11)) == (5, 2, 1)
    assert prime_totals([shift + y for y in alternate], (17, 23)) == (0, 2)
    full = prime_totals([shift + x for x in (143, 152, 156)], primes)
    assert all(have >= need for have, need in zip(full, target))


def verify():
    types = [(h, flag) for h in range(4) for flag in (False, True)]
    checked = 0
    for size in range(1, 4):
        sides = list(combinations_with_replacement(types, size))
        for left, right in combinations_with_replacement(sides, 2):
            curve = supply_curve(left, right)
            assert curve == brute_curve(left, right), (left, right, curve)
            differences = [a - b for a, b in zip(curve, curve[1:])]
            assert differences == sorted(differences)
            checked += 1
    print(f"Checked all quotas on {checked} pairs of height/eligibility profiles.")
    left = (560, 553, 567, 572, 561)
    right = (533, 532, 546, 528, 539)
    orders = [(1, 0, 2, 3, 4), (3, 2, 4, 1, 0)]
    expected = {(1, 0): 6, (1, 1): 6, (2, 0): 6,
                (2, 1): 4, (2, 2): 4, (3, 1): 4}
    for shift in (0, 19712):
        a = tuple(x + shift for x in left)
        b = tuple(y + shift for y in right)
        assert verify_three_prime_example(a, b, (2, 7, 11), orders) == expected
        if shift:
            interval = range(min(a + b), max(a + b) + 1)
            assert all(x % 49 and x % 121 for x in interval)
    verify_three_prime_example((169, 195, 208, 132, 220), (133, 221, 156, 176, 143),
                               (2, 13, 11), [(0, 1, 2, 3, 4), (1, 4, 3, 0, 2)])
    print("Checked all 120 bijections on each of the three arithmetic instances.")
    verify_near_covers()
    print("Verified both 14-position near covers, the adjacent repair, and a 3-position cover.")


if __name__ == "__main__":
    verify()
