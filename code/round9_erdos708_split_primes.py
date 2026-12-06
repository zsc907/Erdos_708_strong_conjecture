from collections import Counter
from itertools import combinations_with_replacement, product
from math import isqrt, prod


def is_prime(value):
    return value >= 2 and all(value % k for k in range(2, isqrt(value) + 1))


def capacity(weight):
    return weight * (weight + 1) // 6


def pick_sizes(n):
    weight = (isqrt(24 * n + 1) - 1) // 2
    if capacity(weight) < n:
        weight += 1
    a = (weight + 1) // 3
    b = weight - 2 * a
    assert a * (a + 1) // 2 + a * b == capacity(weight)
    return weight, a, b


def pick_primes(a, b):
    scale = 1000
    while True:
        low = [p for p in range(scale, 21 * scale // 20 + 1) if is_prime(p)]
        high = [q for q in range(6 * scale // 5, 5 * scale // 4 + 1) if is_prime(q)]
        if len(low) >= a and len(high) >= b:
            return low[:a], high[:b]
        scale *= 2


def crt(congruences):
    modulus = prod(base for _, base in congruences)
    center = sum(rem * (modulus // base) * pow(modulus // base, -1, base)
                 for rem, base in congruences) % modulus
    return center + modulus


def valuation(value, prime):
    count = 0
    while value % prime == 0:
        value //= prime
        count += 1
    return count


def verify(n):
    weight, a, b = pick_sizes(n)
    low, high = pick_primes(a, b)
    pairs = list(combinations_with_replacement(low, 2))
    pairs += sorted(product(low, high), key=prod, reverse=True)[:n - len(pairs)]
    values = sorted(map(prod, pairs))
    assert len(set(values)) == n
    maximum = values[-1]
    center = crt([(p + p**2, p**3) for p in low] +
                 [(q * (q - 1) // 2, q**2) for q in high])
    left = center - (maximum - 1) // 2
    right = left + maximum - 1
    supply = {}
    for p in low + high:
        assert valuation(center, p) == 1
        for site in range(((left + p - 1) // p) * p, right + 1, p):
            if site == center:
                continue
            assert site not in supply
            exponent = valuation(site, p)
            assert exponent == 1 or (p in low and exponent == 2 and site == center - p)
            supply[site] = p, exponent

    demand = Counter(p for pair in pairs for p in pair)
    exponents = {p: sorted((v for q, v in supply.values() if q == p), reverse=True)
                 for p in low + high}

    def minimum_sites(prime, need):
        count = 0
        for exponent in exponents[prime]:
            if need <= 0:
                break
            need -= exponent
            count += 1
        assert need <= 0
        return count

    with_center = 1 + sum(minimum_sites(p, demand[p] - 1) for p in low + high)
    without_center = sum(minimum_sites(p, demand[p]) for p in low + high)
    lower = 2 * n + 1 - weight
    actual = min(with_center, without_center)
    assert actual >= lower
    if n >= 4:
        assert actual == lower
    return n, lower, actual, low, high, maximum


if __name__ == '__main__':
    for n in (1, 2, 3, 4, 5, 12, 15, 24, 40, 100):
        print(verify(n))
