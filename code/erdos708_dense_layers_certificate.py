"""Certify the 32-band density correction above 51/1000.

For a,c,y_j >= 0 with a+c+sum(y_j)=1, the correction is
    a^2/2 + P(c) + sum y_j [Q((c-g_j)_+) + (a-h_j)_+],
where P(c)=c^3/6-c^4/24 and Q(x)=x^2/2-x^3/6. Medium band j has
endpoints u,v and capacity y_j <= log(v/u), with
g_j=log((2/3)/(1-v)) and h_j=log(2(1-u)).
"""

SCALE = 1 << 36
BANDS = 32


def ceil_divide(numerator, denominator):
    return (numerator + denominator - 1) // denominator


def log_upper(numerator, denominator):
    """Upper bound for SCALE*log(numerator/denominator)."""
    a = numerator - denominator
    b = numerator + denominator
    assert 0 <= a < b
    # log(numerator/denominator) = 2*atanh(a/b). Round each term up.
    result = sum(
        ceil_divide(2 * SCALE * a**power, power * b**power)
        for power in range(1, 16, 2)
    )
    # Round the geometric upper bound for the remaining odd powers up.
    return result + ceil_divide(2 * SCALE * a**17 * b**2, 17 * b**17 * (b**2 - a**2))


def medium_bands():
    # Endpoints are u=(2k+j-1)/(6k), v=(2k+j)/(6k), for k=BANDS.
    k = BANDS
    return [
        (
            log_upper(2 * k + j, 2 * k + j - 1),
            log_upper(4 * k, 4 * k - j),
            log_upper(4 * k - j + 1, 3 * k),
        )
        for j in range(1, k + 1)
    ]


def lower_bound(rectangle, bands, total_capacity):
    a0, a1, c0, c1 = rectangle
    if a0 + c0 > SCALE or a1 + c1 + total_capacity < SCALE:
        return None

    # Lower endpoints for increasing costs, upper endpoints for a+c mass
    # already filled. All polynomial evaluations and products round down.
    remaining = max(0, SCALE - a1 - c1)
    result = a0 * a0 // (2 * SCALE)
    result += c0**3 * (4 * SCALE - c0) // (24 * SCALE**3)
    costs = []
    for capacity, g, h in bands:
        x = max(0, c0 - g)
        cost = x * x * (3 * SCALE - x) // (6 * SCALE**2)
        costs.append((cost + max(0, a0 - h), capacity))

    # Relax the mass constraint to its lower bound and fill the cheapest
    # enlarged capacities first. This can only lower the true cost.
    for cost, capacity in sorted(costs):
        amount = min(remaining, capacity)
        result += amount * cost // SCALE
        remaining -= amount
        if not remaining:
            break
    assert not remaining
    return result


def verify():
    bands = medium_bands()
    total_capacity = sum(capacity for capacity, _, _ in bands)
    # Round the certification target up, so the verified inequality is safe.
    target = ceil_divide(51 * SCALE, 1000)
    work = [(0, SCALE, 0, SCALE, 0)]
    feasible_nodes = depth = 0
    smallest = SCALE
    while work:
        a0, a1, c0, c1, level = work.pop()
        bound = lower_bound((a0, a1, c0, c1), bands, total_capacity)
        if bound is None:
            continue
        feasible_nodes += 1
        depth = max(depth, level)
        if bound >= target:
            smallest = min(smallest, bound)
            continue
        assert level < 40, (a0, a1, c0, c1, bound)

        # All bisections are exact dyadic grid points, with no rounding.
        if a1 - a0 >= c1 - c0:
            assert (a0 + a1) % 2 == 0
            mid = (a0 + a1) // 2
            work.extend([(a0, mid, c0, c1, level + 1), (mid, a1, c0, c1, level + 1)])
        else:
            assert (c0 + c1) % 2 == 0
            mid = (c0 + c1) // 2
            work.extend([(a0, a1, c0, mid, level + 1), (a0, a1, mid, c1, level + 1)])

    print(f'{BANDS} bands, {feasible_nodes} feasible nodes, maximum depth {depth}.')
    print(f'All feasible corrections are at least {smallest}/{SCALE} > 51/1000.')
    assert 1000 * smallest > 51 * SCALE


if __name__ == '__main__':
    verify()
