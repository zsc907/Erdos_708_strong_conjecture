"""Verify a deletion inequality counterexample in the abstract moment model."""

from math import comb


BUDGET = 24
COSTS = (7, 13)
CANONICAL = {(1, 1): 5, (3, 0): 4}
ACTUAL = {(0, 0): 1, (2, 0): 6, (1, 5): 1, (4, 0): 1}


def binomial_moment(distribution, powers):
    first, second = powers
    return sum(
        mass * comb(a, first) * comb(b, second)
        for (a, b), mass in distribution.items()
    )


def main():
    first_cost, second_cost = COSTS
    feasible = [
        (a, b)
        for b in range(BUDGET // second_cost + 1)
        for a in range((BUDGET - second_cost * b) // first_cost + 1)
    ]
    assert set(CANONICAL) <= set(feasible)
    for powers in feasible:
        canonical = binomial_moment(CANONICAL, powers)
        actual = binomial_moment(ACTUAL, powers)
        assert canonical == actual, (powers, canonical, actual)
        print(f"moment {powers}: {canonical}/9")

    # D is the linear threshold a + b <= 0. Its one-step expansion is a + b <= 1.
    actual_in_d = ACTUAL[(0, 0)]
    canonical_in_expansion = sum(
        mass for point, mass in CANONICAL.items() if sum(point) <= 1
    )
    assert actual_in_d > canonical_in_expansion
    print(f"P_actual(D) = {actual_in_d}/9")
    print(f"P_canonical(D+) = {canonical_in_expansion}/9")


if __name__ == "__main__":
    main()
