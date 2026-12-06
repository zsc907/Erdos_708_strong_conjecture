"""Certify the Dickman bounds used at the sixth-root threshold.

The Dickman function equals 1 on [0, 1] and satisfies
rho'(x) = -rho(x - 1) / x for x > 1. The integrand rho(x - 1) / x
is nonnegative and decreasing. Left and right rectangle sums therefore
enclose each integration step, with all roundings directed outwards.
"""

from fractions import Fraction


RHO_GRID = 20_000
SCALE = 10**12
V_GRID = 1_000


def ceil_div(numerator, denominator):
    return -(-numerator // denominator)


def dickman_grid():
    lower = [SCALE] * (4 * RHO_GRID + 1)
    upper = lower.copy()
    for i in range(RHO_GRID + 1, len(lower)):
        left = upper[i - 1 - RHO_GRID]
        right = lower[i - RHO_GRID]
        # Lower rho subtracts an upward-rounded upper bound on the integral.
        lower[i] = lower[i - 1] - ceil_div(left, i - 1)
        # Upper rho subtracts a downward-rounded lower bound on the integral.
        upper[i] = upper[i - 1] - right // i
        assert 0 <= lower[i] <= upper[i]
    return lower


def log_upper(x):
    assert 1 <= x <= 2
    z = (x - 1) / (x + 1)
    partial = sum(2 * z ** (2 * j + 1) / (2 * j + 1) for j in range(8))
    # Replacing all omitted denominators by 17 bounds the positive tail above.
    return partial + 2 * z**17 / (17 * (1 - z * z))


def main():
    rho_lower = dickman_grid()
    first_target = Fraction(44, 1000)
    second_target = Fraction(12, 10000)
    assert RHO_GRID % V_GRID == 0

    # Both rho(4-v) and log(v) increase: use the left and right ends.
    first_margins = []
    for i in range(V_GRID, 2 * V_GRID):
        rho_index = 4 * RHO_GRID - i * (RHO_GRID // V_GRID)
        log_bound = log_upper(Fraction(i + 1, V_GRID))
        margin = Fraction(rho_lower[rho_index], SCALE) - log_bound**2 / 2
        first_margins.append((margin, i))

    second_margins = []
    for i in range(V_GRID, 5 * V_GRID // 2):
        # Round 5/v - 1 up at the left end to bound decreasing rho below.
        rho_index = ceil_div((5 * V_GRID - i) * RHO_GRID, i)
        # g rises up to the grid point 2, then decreases.
        g_numerator = i + 1 if i < 2 * V_GRID else 6 * V_GRID - 2 * i
        log_bound = log_upper(Fraction(g_numerator, V_GRID))
        margin = Fraction(rho_lower[rho_index], 4 * SCALE) - log_bound**2 / 6
        second_margins.append((margin, i))

    # For 2 <= z <= 3 the logarithm is constant and both rho terms increase.
    # Below 2, the first positive term of the atanh series bounds log below.
    small_part_margins = []
    for i in range(V_GRID, 2 * V_GRID):
        step = i * (RHO_GRID // V_GRID)
        rho_first = Fraction(rho_lower[5 * RHO_GRID - step], SCALE)
        rho_second = Fraction(rho_lower[4 * RHO_GRID - step], SCALE)
        log_floor = Fraction(2 * (i - V_GRID), i + V_GRID)
        log_ceiling = log_upper(Fraction(i + 1, V_GRID))
        margin = rho_first + rho_second * log_floor / 2 - log_ceiling**2 / 6
        small_part_margins.append((margin, i))

    for margins, target in (
        (first_margins, first_target),
        (second_margins, second_target),
        (small_part_margins, Fraction(48, 10000)),
    ):
        minimum, left = min(margins)
        assert minimum > target, (left, target)
        print(f"{len(margins)} intervals: all margins > {target}")
        print(f"Smallest certified margin is on [{left}/{V_GRID}, {left + 1}/{V_GRID}]")


if __name__ == "__main__":
    main()
