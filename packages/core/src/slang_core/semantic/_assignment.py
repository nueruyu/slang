"""Maximum-weight one-to-one assignment for a rectangular score matrix."""


def best_pairs(scores):
    """Hungarian shortest augmenting paths. Match the smaller side completely."""
    if not scores or not scores[0]:
        return ()
    n, m = len(scores), len(scores[0])
    if n > m:
        return tuple((j, i) for i, j in best_pairs(list(zip(*scores, strict=True))))

    # Column zero anchors the alternating path for each new row.
    rows = [0] * (m + 1)
    previous = [0] * (m + 1)
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    for row in range(1, n + 1):
        rows[0] = row
        column = 0
        slack = [float("inf")] * (m + 1)
        visited = set()
        while rows[column]:
            visited.add(column)
            i = rows[column]
            for j in range(1, m + 1):
                if j in visited:
                    continue
                cost = -scores[i - 1][j - 1] - u[i] - v[j]
                if cost < slack[j]:
                    slack[j] = cost
                    previous[j] = column
            next_column = min(
                (j for j in range(1, m + 1) if j not in visited),
                key=slack.__getitem__,
            )
            delta = slack[next_column]
            for j in range(m + 1):
                if j in visited:
                    u[rows[j]] += delta
                    v[j] -= delta
                else:
                    slack[j] -= delta
            column = next_column
        while column:
            rows[column] = rows[previous[column]]
            column = previous[column]
    return tuple((rows[j] - 1, j - 1) for j in range(1, m + 1) if rows[j])
