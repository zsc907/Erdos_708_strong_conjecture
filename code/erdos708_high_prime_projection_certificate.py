"""Finite anchor-capacity certificate for the high-prime projection.

Fix Z = floor(M**(1/4)). Let p0 < q0 be the first two primes above Z.
For anchor primes Z < p < q, split q into dyadic blocks [L, 2L),
starting at L = q0. The quotient length N = floor(M/(p*q)) is at
most B = floor(((Z+1)**4-1)/(p0*L)). A third prime above q requires
N > q, so blocks with B <= L and all subsequent blocks are empty.

The ratio U/N of quotients with a prime factor greater than q is at
most H = sum(1/t for primes L < t <= B). The denominator in the
Jensen weight bound is at most 1 + S + C/L, where S and C are the
reciprocal sum and count of primes in (Z, 2L). This script certifies
H*(1 + S + C/L) <= 1 by rounding each reciprocal upward to a fixed
integer scale and comparing products exactly.
"""

from argparse import ArgumentParser
from bisect import bisect_right
from fractions import Fraction
from math import isqrt


SCALE = 10**12


def primes_through(limit):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[:2] = b"\x00\x00"
    for p in range(2, isqrt(limit) + 1):
        if sieve[p]:
            start = p * p
            sieve[start::p] = bytes((limit - start) // p + 1)
    return [p for p in range(2, limit + 1) if sieve[p]]


def certify(max_z):
    x_max = max_z + 1
    # Always B < (Z+1)**2. A nonempty block has L**2 < (Z+1)**3.
    limit = max(x_max**2, 2 * isqrt(x_max**3))
    primes = primes_through(limit)
    reciprocal = [0]
    for p in primes:
        reciprocal.append(reciprocal[-1] + (SCALE + p - 1) // p)

    checked = 0
    largest_numerator, largest_denominator = 0, 1
    worst_block = None
    for z in range(1, max_z + 1):
        z_index = bisect_right(primes, z)
        p_min, lower = primes[z_index:z_index + 2]
        max_m = (z + 1)**4 - 1
        while (upper_n := max_m // (p_min * lower)) > lower:
            lower_index = bisect_right(primes, lower)
            upper_n_index = bisect_right(primes, upper_n)
            upper_q_index = bisect_right(primes, 2 * lower - 1)

            h_scaled = reciprocal[upper_n_index] - reciprocal[lower_index]
            s_scaled = reciprocal[upper_q_index] - reciprocal[z_index]
            count = upper_q_index - z_index
            numerator = h_scaled * (SCALE * (lower + count) + lower * s_scaled)
            denominator = SCALE**2 * lower
            if numerator > denominator:
                raise ValueError(f"Unverified block Z={z}, L={lower}, B={upper_n}")

            checked += 1
            if numerator * largest_denominator > largest_numerator * denominator:
                largest_numerator, largest_denominator = numerator, denominator
                worst_block = (z, lower, upper_n)
            lower *= 2

    return checked, worst_block, Fraction(largest_numerator, largest_denominator)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--max-z", type=int, default=1000)
    args = parser.parse_args()
    if args.max_z < 1:
        parser.error("--max-z must be at least 1")

    checked, worst_block, upper = certify(args.max_z)
    print(f"Certified {checked} blocks for 1 <= Z <= {args.max_z}.")
    if worst_block is not None:
        z, lower, upper_n = worst_block
        print(f"Largest upper bound {upper} at Z={z}, L={lower}, B={upper_n}.")
        millionths = (10**6 * upper.numerator + upper.denominator - 1) // upper.denominator
        print(f"Uniform upper bound {millionths}/1000000.")


if __name__ == "__main__":
    main()
