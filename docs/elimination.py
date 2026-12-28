"""Executable teaching model for square real matrices with static diagonal pivots."""
from math import isfinite


def analyze(matrix):
    # H1. Schur complement pattern (docs/README.md, equation 1).
    # A pivot with no missing destinations has zero structural fill.
    active = set(range(len(matrix)))
    pattern = {(i, j) for i in active for j in active if matrix[i][j]}
    original = pattern.copy()
    slots = {edge: index for index, edge in enumerate(sorted(pattern))}
    steps = []
    while active:
        def neighbors(k):
            incoming = sorted(i for i in active - {k} if (i, k) in pattern)
            outgoing = sorted(j for j in active - {k} if (k, j) in pattern)
            return incoming, outgoing

        def cost(k):
            rows, cols = neighbors(k)
            missing = sum((i, j) not in pattern for i in rows for j in cols)
            return missing, len(rows) * len(cols), k

        k = min(active, key=cost)
        if (k, k) not in pattern:
            raise ValueError("missing diagonal, need matching or pivoting")
        rows, cols = neighbors(k)
        # H2. See Cheshmi et al. (2017), Sympiler, for symbolic specialization.
        # This example uses explicit scalar triples.
        # Compile positions once. The numeric pass resets fill slots to zero.
        lower = [(i, slots[i, k]) for i in rows]
        upper = [(j, slots[k, j]) for j in cols]
        updates = []
        for i, left in lower:
            for j, right in upper:
                pattern.add((i, j))
                target = slots.setdefault((i, j), len(slots))
                updates.append((target, left, right))
        steps.append((k, slots[k, k], lower, upper, updates))
        active.remove(k)
    return original, slots, steps


def factor(plan, matrix):
    original, slots, steps = plan
    if {(i, j) for i, row in enumerate(matrix) for j, a in enumerate(row) if a} != original:
        raise ValueError("pattern changed, analyze again")
    values = [matrix[i][j] for i, j in slots]
    for k, diagonal, lower, _, updates in steps:
        pivot = values[diagonal]
        if not isfinite(pivot) or abs(pivot) < 1e-12:
            raise ArithmeticError(f"unsafe teaching pivot {k}")
        for _, left in lower:
            values[left] /= pivot
        for target, left, right in updates:
            values[target] -= values[left] * values[right]
    return values


def solve(plan, values, rhs):
    # See Gilbert and Peierls (1988), REFERENCES.md, for sparse LU.
    # H3 reference traversal. Each lower edge sends a solved value forward.
    # Upper edges read only completed unknowns in the reverse order.
    _, _, steps = plan
    x = list(rhs)
    for k, _, lower, _, _ in steps:
        for i, left in lower:
            x[i] -= values[left] * x[k]
    for k, diagonal, _, upper, _ in reversed(steps):
        x[k] -= sum(values[right] * x[j] for j, right in upper)
        x[k] /= values[diagonal]
    return x


if __name__ == "__main__":
    matrix = [[4, 1, 1], [2, 5, 0], [1, 0, 3]]
    plan = analyze(matrix)
    print("order", [step[0] for step in plan[2]], "slots", len(plan[1]))
    for diagonal in (4, 6):
        matrix[0][0] = diagonal
        values = factor(plan, matrix)
        for rhs in ([diagonal + 2, 7, 4], [1, 2, 3]):
            x = solve(plan, values, rhs)
            residual = max(abs(sum(a * b for a, b in zip(row, x)) - target)
                           for row, target in zip(matrix, rhs)) / max(map(abs, rhs))
            print(diagonal, rhs, x, residual)
            if not residual < 1e-8:
                raise ArithmeticError("residual check failed")
