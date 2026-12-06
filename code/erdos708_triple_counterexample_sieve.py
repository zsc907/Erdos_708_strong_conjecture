"""Sieve deletion-minimal Erdos 708 counterexamples using exact integer counts."""

import argparse
from bisect import bisect_right
from collections import Counter
from functools import cache
from itertools import combinations
from math import isqrt


def components(limit, powers):
    result = []
    for p in range(2, limit + 1):
        if any(p % d == 0 for d in range(2, isqrt(p) + 1)):
            continue
        value = p
        while value <= limit:
            result.append((value, p))
            if not powers:
                break
            value *= p
    return sorted(result)


def degree_core(edges, cap):
    while edges:
        degrees = Counter(p for _, _, bases, _ in edges for p in bases)
        keep = [edge for edge in edges if max(edge[3]) <= cap
                and all(degrees[p] >= d for p, d in zip(edge[2], edge[3]))]
        if len(keep) == len(edges):
            break
        edges = keep
    return edges


def union_floor(M, scale, q, r):
    pair_1 = M // (scale * q)
    pair_2 = M // (scale * r)
    modulus = scale * q * r
    blocks = M // modulus
    ceiling = (M + modulus - 1) // modulus
    return max(pair_1, pair_2, blocks * (q + r - 1), pair_1 + pair_2 - ceiling)


def count_requirements(M, factors, powers):
    p, q, r = factors
    needs = []
    for scale, u, v in ((p, q, r), (q, p, r), (r, p, q)):
        need = 1 + union_floor(M, scale, u, v)
        if not powers:
            prime = scale
            scale *= prime
            while scale * u <= M:
                need += union_floor(M, scale, u, v)
                scale *= prime
        needs.append(need)
    return tuple(needs)


@cache
def common_prime_degree_limit(limit):
    small_values = [0, 1, 2, 4, 5, 6, 8, 9, 11, 12, 14]
    degrees = []
    for m in range(1, limit + 1):
        if m < len(small_values):
            least_n = 3*m - small_values[m] + 1
        else:
            w = (isqrt(24*m + 1) - 1) // 2
            if w*(w+1) < 6*m:
                w += 1
            least_n = m + w
        degrees.append(least_n)
    return bisect_right(degrees, limit)


def has_top_pair(candidates):
    M, (p, q, _), top_bases, _ = candidates[-1]
    for i in range(len(candidates)-2, 0, -1):
        b, (u, v, _), bases, _ = candidates[i]
        if 2*(M-b) >= p*q:
            break
        if len(set(top_bases) & set(bases)) <= 1 and M-candidates[i-1][0] < max(p*q, u*v):
            return True
    return False


def screen(moduli, top, cap, powers, enhanced):
    M, factors, _, _ = top
    min_pair = factors[0] * factors[1]
    candidates = []
    minimum_sizes = {}
    for edge in moduli:
        a, parts, bases, _ = edge
        p, q, r = parts
        blocks = M // a
        ceiling = (M + a - 1) // a
        forced = max(blocks * (p + q + r - 2),
                     M // (p * q) + M // (p * r) + M // (q * r) - 2 * ceiling)
        least_n = (forced + 3) // 2
        if least_n > cap or blocks * (q + r - 1) >= cap:
            continue
        needs = count_requirements(M, parts, powers)
        if max(needs) <= cap:
            candidates.append((a, parts, bases, needs))
            minimum_sizes[a] = least_n

    while len(candidates) >= 2 and candidates[-1][0] == M:
        if 2 * (M - candidates[-2][0]) >= min_pair:
            return None
        if enhanced and not has_top_pair(candidates):
            return None
        cap = min(cap, len(candidates))
        degree_cap = common_prime_degree_limit(cap) if enhanced else cap
        kept = degree_core([edge for edge in candidates if minimum_sizes[edge[0]] <= cap], degree_cap)
        if len(kept) == len(candidates):
            least_n = max(minimum_sizes[M], *candidates[-1][3])
            return least_n, cap, len(candidates)
        candidates = kept
    return None


def sieve(limit, powers, enhanced):
    edges = []
    degree_cap = common_prime_degree_limit(limit) if enhanced else limit
    for triple in combinations(components(degree_cap - 2, powers), 3):
        (p, bp), (q, bq), (r, br) = triple
        if q + r <= degree_cap and len({bp, bq, br}) == 3:
            edges.append((p * q * r, (p, q, r), (bp, bq, br), (q + r, p + r, p + q)))
    original_count = len(edges)
    edges = sorted(degree_core(edges, degree_cap))
    values = [edge[0] for edge in edges]
    checked = 0
    survivors = []
    for i in range(1, len(edges)):
        M, (p, q, _), _, _ = edges[i]
        if 2 * (M - values[i - 1]) >= p * q:
            continue
        checked += 1
        cap = min(limit, (M - 1) // 2, i + 1)
        # Each candidate contributes at least eight pair-multiple sites per full period.
        # This bisect only discards products that already exceed the cover budget by that count.
        first = bisect_right(values, M // ((2 * cap - 2) // 8 + 1), 0, i + 1)
        result = screen(edges[first:i + 1], edges[i], cap, powers, enhanced)
        if result is not None:
            survivors.append((M, result))
    print(f'initial triples={original_count}; after degree pruning={len(edges)}; maxima checked={checked}')
    print(f'surviving maxima={len(survivors)} for n <= {limit}')
    for M, (least_n, cap, count) in survivors[:10]:
        print(f'M={M}: possible size {least_n}..{cap}; {count} remaining triples')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('limit', type=int)
    parser.add_argument('--prime-powers', action='store_true', help='screen minimal slot-cover counterexamples')
    parser.add_argument('--enhanced', action='store_true', help='apply the common-prime and two-deletion bounds')
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('limit must be positive')
    if args.enhanced and args.prime_powers:
        parser.error('the enhanced bounds apply to squarefree triples')
    sieve(args.limit, args.prime_powers, args.enhanced)
