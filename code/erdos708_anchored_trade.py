"""Compress a family of squarefree triples by reassigning one prime per triple."""

import argparse
from collections import Counter, deque
from math import isqrt, prod


def max_flow(graph, source, sink):
    flow = 0
    while True:
        level = [-1] * len(graph)
        level[source] = 0
        queue = deque([source])
        while queue:
            u = queue.popleft()
            for v, _, capacity in graph[u]:
                if capacity and level[v] < 0:
                    level[v] = level[u] + 1
                    queue.append(v)
        if level[sink] < 0:
            return flow, {i for i, depth in enumerate(level) if depth >= 0}
        cursor = [0] * len(graph)

        def send(u, amount):
            if u == sink:
                return amount
            while cursor[u] < len(graph[u]):
                arc = graph[u][cursor[u]]
                v, reverse, capacity = arc
                if capacity and level[v] == level[u] + 1:
                    sent = send(v, min(amount, capacity))
                    if sent:
                        arc[2] -= sent
                        graph[v][reverse][2] += sent
                        return sent
                cursor[u] += 1
            return 0

        while sent := send(source, sum(edge[2] for edge in graph[source])):
            flow += sent


def anchored_realization(triples, omitted, cap):
    anchors = Counter(t[:omitted] + t[omitted+1:] for t in triples)
    moving = Counter(t[omitted] for t in triples)
    ps = list(moving)
    qs = list(anchors)
    sink = 1 + len(ps) + len(qs)
    graph = [[] for _ in range(sink + 1)]

    def connect(u, v, capacity):
        edge = [v, len(graph[v]), capacity]
        graph[v].append([u, len(graph[u]), 0])
        graph[u].append(edge)
        return edge

    arcs = []
    for i, p in enumerate(ps, 1):
        connect(0, i, moving[p])
    for j, (u, v) in enumerate(qs, 1 + len(ps)):
        connect(j, sink, anchors[u, v])
        for i, p in enumerate(ps, 1):
            if p in (u, v) or p*u*v > cap:
                continue
            proposed = tuple(sorted((p, u, v)))
            if proposed[omitted] == p:
                arcs.append((proposed, connect(i, j, 1)))

    flow, reachable = max_flow(graph, 0, sink)
    if flow == len(triples):
        outcome = sorted(t for t, arc in arcs if arc[2] == 0)
        assert len(set(outcome)) == len(triples)
        assert Counter(p for t in outcome for p in t) == Counter(p for t in triples for p in t)
        assert max(map(prod, outcome)) <= cap
        return outcome, None

    left = [p for i, p in enumerate(ps, 1) if i in reachable]
    right = [pair for i, pair in enumerate(qs, 1 + len(ps)) if i in reachable]
    return None, (flow, left, right)


def compress(triples, omitted):
    low = 0
    high = max(map(prod, triples))
    solution = triples
    near_top_cut = None
    while high - low > 1:
        cap = (low + high) // 2
        candidate, cut = anchored_realization(triples, omitted, cap)
        if candidate is None:
            low = cap
            near_top_cut = cut
        else:
            high, solution = max(map(prod, candidate)), candidate
    return high, solution, near_top_cut


def parse_triple(text):
    values = tuple(sorted(int(x) for x in text.split(',')))
    if len(values) != 3 or len(set(values)) != 3:
        raise argparse.ArgumentTypeError('enter three distinct primes separated by commas')
    if any(p < 2 or any(p % d == 0 for d in range(2, isqrt(p) + 1)) for p in values):
        raise argparse.ArgumentTypeError('all three components must be prime')
    return values


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('triples', nargs='+', type=parse_triple)
    args = parser.parse_args()
    if len(set(args.triples)) != len(args.triples):
        parser.error('triples must be distinct')
    for i, name in enumerate(('smallest', 'middle', 'largest')):
        top, triples, cut = compress(args.triples, i)
        print(f'Reassigned {name} prime: max={top}, products={sorted(map(prod, triples))}')
        if cut:
            print(f'At cap {top-1}, maximum flow {cut[0]}, reachable primes={cut[1]}, anchors={cut[2]}')
