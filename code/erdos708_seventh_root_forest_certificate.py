"""Certify the Dickman margin for the seventh-root forest bound.

Every box is checked with integer arithmetic and outward rounding. Values,
coordinates, and bounds use the common fixed-point scale SCALE. The only
floating-point operation is the final display of the certified margin.
"""

from fractions import Fraction
from functools import lru_cache


SCALE = 10**12
RHO_GRID = 40_000
RHO_STEP = SCALE // RHO_GRID
TARGET = 3 * SCALE // 10_000


def ceil_div(numerator, denominator):
    return -(-numerator // denominator)


def dickman_grid():
    """Enclose rho on [0, 5] by the left and right rectangle rule."""
    assert RHO_STEP * RHO_GRID == SCALE
    lower = [SCALE] * (5 * RHO_GRID + 1)
    upper = lower.copy()
    for i in range(RHO_GRID + 1, len(lower)):
        # The integrand rho(x - 1) / x is decreasing and nonnegative.
        left = upper[i - 1 - RHO_GRID]
        right = lower[i - RHO_GRID]
        lower[i] = lower[i - 1] - ceil_div(left, i - 1)
        upper[i] = upper[i - 1] - right // i
        assert 0 <= lower[i] <= upper[i]
    return lower


@lru_cache(maxsize=16_384)
def log_bounds(value):
    """Bound log(value / SCALE) using the positive atanh series."""
    assert SCALE <= value <= ceil_div(7 * SCALE, 3)
    ratio = Fraction(value - SCALE, value + SCALE)
    partial = sum(2 * ratio ** (2 * j + 1) / (2 * j + 1) for j in range(12))
    tail = 2 * ratio**25 / (25 * (1 - ratio * ratio))
    upper = partial + tail
    return (
        partial.numerator * SCALE // partial.denominator,
        ceil_div(upper.numerator * SCALE, upper.denominator),
    )


@lru_cache(maxsize=65_536)
def exp_lower(value):
    """Lower bound exp(value / SCALE) by a positive Taylor polynomial."""
    assert 0 <= value <= SCALE
    term = total = SCALE
    for j in range(1, 13):
        term = term * value // (j * SCALE)
        total += term
    return total


@lru_cache(maxsize=32_768)
def left_exponentials(value, count):
    return tuple(exp_lower(i * value // count) for i in range(count))


def integral_lower(rho, b, bound, lam, count):
    """Lower Riemann sums for both nondecreasing integrands in D."""
    # Insert ceil(x / RHO_STEP) into the decreasing lower table. For x <= 1,
    # including negative x, rho is exactly one.
    offsets = [bound - item + RHO_STEP - 1 for item in left_exponentials(lam, count)]
    first = sum(rho[max(0, offset // RHO_STEP)] for offset in offsets)
    if b == 0:
        return first // count
    other = left_exponentials(b, count)
    second = sum(
        rho[max(0, (offset - amount) // RHO_STEP)]
        for offset in offsets
        for amount in other
    )
    return first // count + b * second // (2 * SCALE * count * count)


def tail_upper(bound, g, lam):
    """Upper bound T, with bound low, g high, and lambda low.

    Write delta = 4 - d = (4 - B/g)/(1 - exp(-lambda)). On the
    positive range it increases with g and decreases with B and lambda.
    The derivative of T with respect to delta is one eighth of
    delta**2 - 6*(delta - 2)_+**2 + 8*(delta - 3)_+**2. This is
    nonnegative on [0, 2] and [2, 3], and equals 3*(delta - 4)**2
    before division by eight on [3, 4].
    """
    numerator = 4 * g - bound
    if numerator <= 0:
        return 0
    exponential = exp_lower(lam)
    if exponential == SCALE:
        return SCALE
    delta = ceil_div(numerator * exponential * SCALE, g * (exponential - SCALE))
    if delta >= 4 * SCALE:
        return SCALE
    value = (
        delta**3
        - 6 * max(0, delta - 2 * SCALE) ** 3
        + 8 * max(0, delta - 3 * SCALE) ** 3
    )
    return ceil_div(value, 24 * SCALE * SCALE)


def box_margin(rho, low, high):
    z_lo, bound_lo, lam_lo = low
    z_hi, bound_hi, lam_hi = high
    if z_lo + bound_lo > 7 * SCALE:
        return None
    z_hi = min(z_hi, 7 * SCALE - bound_lo)
    bound_hi = min(bound_hi, 7 * SCALE - z_lo)
    g_hi = min(
        z_hi,
        ceil_div(bound_hi, 2),
        ceil_div(7 * SCALE, 3),
        max(2 * SCALE, 7 * SCALE - 2 * z_lo),
    )
    lam_hi = min(lam_hi, log_bounds(g_hi)[1])
    if lam_lo > lam_hi:
        return None
    high = (z_hi, bound_hi, lam_hi)

    # Both integrands increase with lambda. The second term also increases
    # with b, and both terms decrease with B.
    b = log_bounds(min(z_lo, 2 * SCALE))[0]
    coarse = ceil_div(lam_hi * lam_hi, 6 * SCALE)
    margin = integral_lower(rho, b, bound_hi, lam_lo, 1) - coarse
    if margin > TARGET:
        return margin, high

    tail = tail_upper(bound_lo, g_hi, lam_lo)
    penalty = min(coarse, ceil_div(lam_hi * lam_hi * (4 * tail + lam_hi), 24 * SCALE * SCALE))
    margin += coarse - penalty
    if margin > TARGET:
        return margin, high

    for count in (4, 8, 16, 32, 64):
        refined = integral_lower(rho, b, bound_hi, lam_lo, count) - penalty
        if refined > TARGET:
            return refined, high
        # Stop spending quadrature work on clear failures. Subdivision is
        # still a valid option regardless of how much this estimate improves.
        if TARGET - refined > 3 * (refined - margin) + TARGET:
            return refined, high
        margin = refined
    return margin, high


def certify():
    rho = dickman_grid()
    work = [((SCALE, 2 * SCALE, 0), (4 * SCALE, 6 * SCALE, SCALE))]
    certified = 0
    discarded = 0
    minimum = SCALE
    while work:
        low, high = work.pop()
        result = box_margin(rho, low, high)
        if result is None:
            discarded += 1
            continue
        margin, high = result
        if margin > TARGET:
            certified += 1
            minimum = min(minimum, margin)
            continue

        widths = [right - left for left, right in zip(low, high)]
        axis = max(range(3), key=lambda i: widths[i] * (1, 1, 4)[i])
        middle = (high[axis] + low[axis]) // 2
        if not low[axis] < middle < high[axis]:
            raise AssertionError((low, high, margin))
        left_high = high[:axis] + (middle,) + high[axis + 1:]
        right_low = low[:axis] + (middle,) + low[axis + 1:]
        work.append((right_low, high))
        work.append((low, left_high))

    print(f"{certified} boxes certified, {discarded} empty boxes discarded.")
    print(f"D - E > {Fraction(TARGET, SCALE)}.")
    print(f"Smallest checked lower bound: {minimum / SCALE:.10f}.")


if __name__ == "__main__":
    certify()
