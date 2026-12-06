"""Check Hall matching from squarefree triples to interval pair multiples."""

import argparse
from itertools import chain, combinations
from math import isqrt, prod
from random import Random


def hall_obstruction(adjacency):
    slots = {}
    used = 0
    for index, sites in sorted(enumerate(adjacency), key=lambda item: item[1].bit_count()):
        fresh = sites & ~used
        if fresh:
            bit = fresh & -fresh
            slots[bit] = index
            used |= bit
            continue

        queue = [index]
        parent = {index: 0}
        visited_sites = 0
        final_bit = 0
        final_left = index
        for left in queue:
            choices = adjacency[left] & ~visited_sites
            while choices:
                bit = choices & -choices
                choices ^= bit
                visited_sites |= bit
                previous = slots.get(bit)
                if previous is None:
                    final_bit, final_left = bit, left
                    break
                if previous not in parent:
                    parent[previous] = (left, bit)
                    queue.append(previous)
            if final_bit:
                break
        if not final_bit:
            assert visited_sites.bit_count() < len(parent)
            return tuple(parent), visited_sites.bit_count()
        used |= final_bit
        while parent[final_left]:
            slots[final_bit] = final_left
            final_left, final_bit = parent[final_left]
        slots[final_bit] = final_left
    return None


def sparse_hall_obstruction(adjacency):
    slots = {}
    order = sorted(range(len(adjacency)), key=lambda i: sum(map(len, adjacency[i])))
    for index in order:
        queue = [index]
        parent = {index: None}
        visited_sites = set()
        free = None
        for left in queue:
            for x in chain.from_iterable(adjacency[left]):
                if x in visited_sites:
                    continue
                visited_sites.add(x)
                previous = slots.get(x)
                if previous is None:
                    free = (left, x)
                    break
                if previous not in parent:
                    parent[previous] = (left, x)
                    queue.append(previous)
            if free is not None:
                break
        if free is None:
            assert len(visited_sites) < len(parent)
            return tuple(parent), len(visited_sites)
        left, x = free
        while True:
            slots[x] = left
            if parent[left] is None:
                break
            left, x = parent[left]
    return None


def crt(primes, residues):
    period = prod(primes)
    total = 0
    for p, r in zip(primes, residues):
        q = period // p
        total += q * pow(q, -1, p) * r
    return total % period


def build_windows(primes, max_exact_period, samples, rng):
    period = prod(primes)
    if period <= max_exact_period:
        return range(period)
    starts = [0]
    for _ in range(samples):
        style = rng.randrange(4)
        if style == 0:
            starts.append(rng.randrange(period))
        elif style == 1:
            starts.append(-rng.randrange(1, period.bit_length()**3) % period)
        else:
            hubs = [rng.randrange(10**5) for _ in range(2 if style == 2 else 4)]
            starts.append(crt(primes, [-rng.choice(hubs) % p for p in primes]))
    return starts


def probe(primes, samples, exact_limit, smallest, cutoff_limit):
    if len(set(primes)) != len(primes) or any(p < 2 or any(p % d == 0 for d in range(2, isqrt(p)+1)) for p in primes):
        raise ValueError('prime support must consist of distinct primes')
    rng = Random(708)
    triples = sorted((prod(t), t) for t in combinations(primes, 3))
    tests = 0
    if cutoff_limit and len(triples) > cutoff_limit:
        indices = sorted({i * (len(triples)-1) // (cutoff_limit-1) for i in range(cutoff_limit)})
    else:
        indices = range(len(triples))
    for i in indices:
        M = triples[i][0]
        if smallest:
            pairs = [(p*q,) for _, (p, q, _) in triples[:i+1]]
        else:
            pairs = [(p*q, p*r, q*r) for _, (p, q, r) in triples[:i+1]]
        pair_divisors = sorted({d for group in pairs for d in group})
        remap = {d: j for j, d in enumerate(pair_divisors)}
        indices_by_triple = [tuple(remap[d] for d in group) for group in pairs]
        dense = M <= 1_000_000
        if dense:
            base_masks = [sum(1 << x for x in range(0, M, d)) for d in pair_divisors]
            M_mask = (1 << M) - 1
        for start in build_windows(primes, exact_limit, samples, rng):
            if dense:
                masks = [(mask << (-start % d)) & M_mask for d, mask in zip(pair_divisors, base_masks)]
                if smallest:
                    adjacency = [masks[j] for (j,) in indices_by_triple]
                else:
                    adjacency = [masks[j] | masks[k] | masks[l] for j, k, l in indices_by_triple]
                result = hall_obstruction(adjacency)
            else:
                intervals = [range(-start % d, M, d) for d in pair_divisors]
                adjacency = [tuple(intervals[j] for j in group) for group in indices_by_triple]
                result = sparse_hall_obstruction(adjacency)
            tests += 1
            if result:
                left, count = result
                result_triples = [triples[j] for j in left]
                print(f'Hall failure: start={start}, M={M}, subset={result_triples}, sites={count}, tests={tests}')
                return
    print(f'No Hall failure in {tests} windows, support={primes}, smallest_pair={smallest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('primes', nargs='+', type=int)
    parser.add_argument('--samples', type=int, default=300)
    parser.add_argument('--exact-limit', type=int, default=30030)
    parser.add_argument('--smallest', action='store_true')
    parser.add_argument('--cutoffs', type=int, default=0)
    opts = parser.parse_args()
    if len(opts.primes) < 3:
        parser.error('need at least three primes')
    if opts.cutoffs == 1:
        parser.error('use zero or at least two cutoffs')
    probe(sorted(opts.primes), opts.samples, opts.exact_limit, opts.smallest, opts.cutoffs)
