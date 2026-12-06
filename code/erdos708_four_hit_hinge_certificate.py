"""Certify the scalar bound used for the four-hit hinge inequality.

For 1 <= r <= 3 the required bound is
    (1 + log(4 / (r + 1))) * (log(r) - J(r)) < 199 / 200,
where J is zero below 2 and is half the integral of
log(r - x) / x over 1 <= x <= r - 1 above 2.

On [1, 2] the product with J = 0 is increasing. On [2, 3],
log(r - x) >= 2 * (r - x - 1) / r and Jensen's inequality give
J(r) >= (r - 2)**2 / (2 * r * (1 + (r - 2) / 3)).
This lower bound is increasing. On each grid interval, bound the
prefactor and the subtraction at the left end and log(r) at the right.
"""

from fractions import Fraction


def log_upper(x):
    """Upper bound at x >= 1 from the positive atanh series."""
    assert 1 <= x <= 3
    z = (x - 1) / (x + 1)
    partial = sum(2 * z ** (2 * j + 1) / (2 * j + 1) for j in range(8))
    # Replace every omitted denominator by 17 to bound the tail above.
    return partial + 2 * z**17 / (17 * (1 - z * z))


def integral_lower(r):
    u = r - 2
    return u * u / (2 * r * (1 + u / 3))


def main():
    target = Fraction(199, 200)
    small_range_bound = (1 + log_upper(Fraction(4, 3))) * log_upper(Fraction(2))
    assert small_range_bound < target

    grid_size = 200
    worst_bound = Fraction(0)
    worst_index = 0
    for index in range(grid_size):
        left = 2 + Fraction(index, grid_size)
        right = left + Fraction(1, grid_size)
        prefactor = 1 + log_upper(4 / (left + 1))
        remainder = log_upper(right) - integral_lower(left)
        assert remainder >= 0
        upper_bound = prefactor * remainder
        assert upper_bound < target, (left, right)
        if upper_bound > worst_bound:
            worst_bound = upper_bound
            worst_index = index

    reported_bound = Fraction(994562, 1000000)
    assert worst_bound < reported_bound
    print(f"Verified [1, 2] and {grid_size} intervals in [2, 3]: all < {target}")
    print(f"Largest interval bound occurs at grid index {worst_index} (zero-based)")
    print("Largest interval bound < 994562/1000000")


if __name__ == "__main__":
    main()
