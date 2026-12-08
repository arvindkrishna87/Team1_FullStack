"""Exact-grid checks for the Presentation 4 Mathlete examples. Python 3."""
from itertools import product
from math import isclose, log, pi, sin

A, B, O, C = (.25, .25), (.75, .75), (.5, .5), (.75, .25)
grid = list(product([i / 20 for i in range(21)], repeat=2))


def squared_distance(x, y):
    return sum((a - b) ** 2 for a, b in zip(x, y))


def flat(x):
    return .20 + .002 * squared_distance(x, O)


def ridge(x):
    return .20 + .20 * (x[0] - x[1]) ** 2


def moving(x, center):
    return .20 + .40 * squared_distance(x, center)


def regret_matrix(rows):
    return [[loss - min(row) for loss in row] for row in rows]


def minimax(rows):
    return min(map(max, zip(*regret_matrix(rows))))


def worst_group(w):
    return -log(min(.1 + .8 * w, .9 - .8 * w))


def pooled(w, p):
    return -p * log(.1 + .8 * w) - (1 - p) * log(.9 - .8 * w)


def check(actual, expected):
    if not isclose(actual, expected, abs_tol=1e-10):
        raise ValueError(f"expected {expected}, got {actual}")


def run():
    f = list(map(flat, grid))
    check(max(f) - min(f), .001)
    check(flat(A) - min(f), .00025)
    check(ridge(C) - ridge(A), .05)
    check(max(ridge((u, u)) for u, _ in grid) - ridge(A), 0)
    rows = [[moving(x, center) for x in grid] for center in (A, B)]
    common = minimax(rows)
    check(common, .05)
    check(moving(A, B) - moving(B, B), .20)
    for x in grid:
        avg = (moving(x, A) + moving(x, B)) / 2 - .2
        check(avg, .05 + .4 * squared_distance(x, O))
    # Inclusive tolerance: the midpoint just qualifies at .05.
    eps = 1e-10
    for tolerance, expected in [(.02, 0), (.05, 1)]:
        marked = sum(max(pair) <= tolerance + eps
                     for pair in zip(*regret_matrix(rows)))
        check(marked, expected)
    # The finite candidate family matters when the compromise is absent.
    check(minimax([[moving(x, c) for x in (A, B)] for c in (A, B)]), .2)
    # Finite probes can mistake separated good regions for a ridge.
    def broken(x):
        return ridge(x) + .1 * sin(2 * pi * (x[0] - .25)) ** 2
    for x in (A, B, C):
        check(broken(x), ridge(x))
    check(broken(O) - ridge(O), .1)
    # Common optimum exists; transferring a tied winner can still cost .1.
    check(minimax([[0, 0], [.1, 0]]), 0)
    # A uniform epsilon error can move minimax regret by exactly 2 epsilon.
    check(minimax([[0, .10], [.10, 0]]) -
          minimax([[.01, .09], [.09, .01]]), .02)
    weights = [i / 1000 for i in range(1001)]
    check(min(weights, key=worst_group), .5)
    check(min(weights, key=lambda w: pooled(w, .5)), .5)
    check(min(weights, key=lambda w: pooled(w, .8)), .875)
    for w, prob in [(0, .1), (1, .1), (.5, .5), (.8, .26), (.875, .2)]:
        check(worst_group(w), -log(prob))
    for w in weights:
        check(w * .73 + (1 - w) * .73, .73)
    print(f"Grid {len(grid)}, flat range {max(f)-min(f):.3f}, "
          f"ridge step {ridge(C)-ridge(A):.3f}, moving minimax {common:.3f}")
    for w in (1, .5, .8, .875):
        print(f"A weight {w:.3f}: worst-group log loss {worst_group(w):.6f}")
    print("All checks passed.")


if __name__ == "__main__":
    run()
