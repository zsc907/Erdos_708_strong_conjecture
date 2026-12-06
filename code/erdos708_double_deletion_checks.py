"""Exact checks for two Erdos 708 examples and the double-deletion criterion."""

from collections import Counter, defaultdict
from itertools import combinations
from math import isqrt, prod
from random import Random


def primes_up_to(limit):
    prime = bytearray(b'\x01') * (limit + 1)
    prime[:2] = b'\x00\x00'
    for p in range(2, isqrt(limit) + 1):
        if prime[p]:
            prime[p*p::p] = bytes((limit - p*p) // p + 1)
    return [p for p in range(2, limit + 1) if prime[p]]


def valuation(x, p):
    value = 0
    while x % p == 0:
        x //= p
        value += 1
    return value


def check_two_swap_example():
    special = (83, 89, 97, 101, 103, 107)
    a = 89 * 97 * 103
    b = 83 * 101 * 107
    M = b
    pair_products = [p * q for p, q in combinations(special, 2)]
    occupied = {x for pair in pair_products for x in range(pair, M + 1, pair)}
    needs = {p: sum(valuation(x, p) for x in occupied) for p in special}
    n0 = sum(needs.values())
    supplied_twos = sum(valuation(x, 2) for x in occupied)
    primes = primes_up_to(M // 2)
    pool = [q for q in primes if max(M // min(pair_products), max(special)) < q <= M // (2 * max(special))]
    A0 = {2 * p * q for p in special for q in pool[:needs[p]]}
    assert len(A0) == n0 and all(x < M for x in A0)
    requests = Counter(q for p in special for q in pool[:needs[p]])
    joint_count = len(occupied) - supplied_twos
    B = set(occupied)
    for q, count in requests.items():
        for j in range(count):
            before = len(B)
            B.add(q * (2*j + 1) * (2 if joint_count else 1))
            assert len(B) == before + 1
            if joint_count:
                joint_count -= 1
    assert joint_count == 0
    single_twos = [2*p for p in primes if p > pool[-1]][:n0 - len(occupied)]
    B.update(single_twos)
    support = (2, *special, *requests)
    expected = {2: n0, **needs, **requests}
    supplied = {p: sum(valuation(x, p) for x in B) for p in support}
    assert len(B) == 2*n0 and max(B) <= M and supplied == expected
    assert all(x in occupied for x in B if sum(x % p == 0 for p in special) >= 2)
    A = A0 | {a, b}
    assert len(A) == n0 + 2 and 1 <= min(A) <= max(A) == M
    swapped = (B - set(single_twos[:2])) | {2*special[0], 2*special[1]}
    repaired = swapped | set(special[2:])
    assert len(swapped) == len(B)
    assert len(repaired) == 2*len(A)
    for p, demand in expected.items():
        assert sum(valuation(x, p) for x in repaired) >= demand + (p in special)
    print(f'Double-deletion example: n={len(A)}, M={M}, |B|={len(B)}, |R|={len(occupied)}')
    print('Six new positions are necessary; two exchanges followed by four additions attain net four.')


def check_three_edge_trade():
    start = ((3, 7, 23), (2, 17, 19), (5, 11, 13))
    end = ((5, 7, 17), (2, 13, 23), (3, 11, 19))
    assert sorted(p for edge in start for p in edge) == sorted(p for edge in end for p in edge)
    M = max(map(prod, start))
    alternatives = []
    for e, f in combinations(start, 2):
        best = None
        for p in e:
            for q in f:
                maximum = max(prod(e) // p * q, prod(f) // q * p)
                best = maximum if best is None else min(best, maximum)
        alternatives.append(best)
    assert all(value > M for value in alternatives)
    assert max(map(prod, end)) < M
    print(f'Three-edge trade: {sorted(map(prod, start))} -> {sorted(map(prod, end))}')
    print(f'Every admissible first two-edge move would exceed {M}; pair minima are {alternatives}.')


def check_residual_criterion():
    rng = Random(708)
    for _ in range(4000):
        shared = rng.randrange(3)
        cap = tuple(rng.randrange(m + 1) for m in (2,)*shared + (1,)*(6 - 2*shared))
        sites = [tuple(rng.randrange(d + 1) for d in cap) for _ in range(rng.randrange(1, 11))]
        if any(sum(site[p] for site in sites) < d for p, d in enumerate(cap)):
            continue
        demand = sum(cap)
        if demand <= 4:
            predicted = True
        elif demand == 5:
            predicted = any(sum(site) >= 2 for site in sites)
        else:
            predicted = any(sum(site) >= 3 for site in sites) or any(
                sum(min(d, a+b) for d, a, b in zip(cap, u, v)) >= 4
                for u, v in combinations(sites, 2)
            )
        reachable = {(0,)*len(cap): 0}
        for site in sites:
            for state, k in list(reachable.items()):
                if k >= 4:
                    continue
                end = tuple(min(d, a+b) for d, a, b in zip(cap, state, site))
                reachable[end] = min(k+1, reachable.get(end, 5))
        assert predicted == (cap in reachable), (cap, sites)
    print('Residual criterion checked against exact capped-valuation dynamic programming.')


if __name__ == '__main__':
    check_two_swap_example()
    check_three_edge_trade()
    check_residual_criterion()
