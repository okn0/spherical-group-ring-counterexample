"""Finite checks for Section 4 of spherical-group-ring-isomorphism.tex.

The input is Hertweck's action in Janssens, Sections 3.1.2 and 6.2.
Use integer coordinates on the nonabelian group of order 97^3 and record
97th roots of unity by their exponents. No floating point arithmetic.

The checks cover the specified group actions. They do not reprove the
group basis theorem, Weiss rigidity or any spectral lifting statement.
"""
from collections import Counter, deque
from itertools import product

L = 97
A = 19


def require(condition, msg):
    if not condition:
        raise AssertionError(msg)


def mul(x, y):
    # r^a s^b z^c with r^-1 s r = z s
    a, b, c = x
    d, e, f = y
    return ((a + d) % L, (b + e) % L, (c + f + b * d) % L)


def delta(x):
    a, b, c = x
    return (b, A * a % L, A * (a * b - c) % L)


def check_delta():
    r, s, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    require(mul(s, r) == mul(mul(r, s), z), "commutator orientation")
    require(delta(r) == (0, A, 0) and delta(s) == r
            and delta(z) == (0, 0, -A % L), "generator images")
    orders = {a: next(t for t in range(1, L) if pow(a, t, L) == 1)
              for a in (2, A, -A)}
    require(orders == {2: 48, A: 32, -A: 32}, "orders of scalars")
    require(pow(A, 16, L) == L - 1, "return on r and s")
    count = 0
    for x in product(range(L), repeat=3):
        a, b, c = x
        dx = delta(x)
        require(delta(dx) == (A * a % L, A * b % L, A**2 * c % L),
                "square of delta")
        for g in (r, s, z):
            require(delta(mul(x, g)) == mul(dx, delta(g)),
                    "multiplication by a generator")
        count += 1
    require(count == L**3, "all elements of D")
    for x in (r, s, z):
        image = x
        for _ in range(32):
            image = delta(image)
        a, b, c = x
        require(image == (-a % L, -b % L, c), "delta^32 on generators")
    print("Orders mod 97:", orders)
    print("D: verified delta^2 and all", 3 * count, "right-generator products")


def check_blocks():
    # A central character labelled k is transported by the inverse multiplier.
    multiplier = pow(-A, -1, L)
    remaining = set(range(1, L))
    cycles = []
    while remaining:
        k = min(remaining)
        orbit = []
        t = k
        while t not in orbit:
            remaining.remove(t)
            orbit.append(t)
            t = t * multiplier % L
        require(t == k, "permutation orbit")
        cycles.append(len(orbit))
    require(cycles == [32] * 3, "central character lengths")
    # Translation and multiplication by a root give monomial matrices.
    # Column j is encoded by (target row, exponent of the nonzero entry).
    def act(x, j, k):
        a, b, c = x
        return ((j + a) % L, k * (c + b * j) % L)

    for k in range(1, L):
        require(len({k * a % L for a in range(L)}) == L,
                "diagonal Fourier projectors distinct")
        for j in range(L):
            for x in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                a, b, c = x
                row, phase = act(x, -j % L, k)
                require((-row % L, phase) == act((-a, -b, c), j, k),
                        "return conjugates generators by index negation")
    # Matrix positions are permuted by the same involution on all blocks.
    positions = {(-i % L, -j % L) for i, j in product(range(L), repeat=2)}
    require(len(positions) == L**2, "matrix unit permutation")
    require(L**2 + (L - 1) * len(positions) == L**3, "total matrix rank")
    print("Nonlinear central-character cycle lengths:", cycles)
    print("Return action: verified", (L - 1) * L * 3,
          "generator columns and", len(positions), "matrix positions per block")


def compose(first, second):
    # Right action. An entry (source, power) denotes delta^power of that input.
    return tuple((first[i][0], (first[i][1] + exponent) % 64)
                 for i, exponent in second)


IDENTITY = tuple((i, 0) for i in range(8))


def power(word, n):
    out = IDENTITY
    while n:
        if n & 1:
            out = compose(out, word)
        n >>= 1
        word = compose(word, word)
    return out


def check_wreath():
    def permute_pairs(seq):
        return tuple((2 * i + slot, 32 if twisted else 0)
                     for i, twisted in seq for slot in (0, 1))

    a = tuple((i ^ 1, i % 2) for i in range(8))
    w = permute_pairs(((3, 1), (0, 0), (1, 0), (2, 0)))
    b = permute_pairs(((0, 0), (3, 1), (2, 1), (1, 1)))
    c = permute_pairs(((0, 0), (1, 1), (2, 0), (3, 1)))
    require(power(a, 64) == tuple((i, 32) for i in range(8)), "rho^64")
    for g, order in ((a, 128), (w, 8), (b, 2), (c, 2)):
        require(power(g, order) == IDENTITY and power(g, order // 2) != IDENTITY,
                "orders on D^8")
    for x, y in product((a, b, c), repeat=2):
        require(compose(x, y) == compose(y, x), "commuting outer generators")
    for x, d in ((a, 1), (b, 7), (c, 5)):
        require(compose(w, x) == compose(x, power(w, d)), "action on w")
    # The second entry is the exponent of the order-128 scalar on M.
    moves = ((a, 1), (w, 0), (b, 0), (c, 0))
    seen = {(IDENTITY, 0)}
    queue = deque(seen)
    while queue:
        h, k = queue.popleft()
        for g, e in moves:
            v = compose(h, g), (k + e) % 128
            if v not in seen:
                seen.add(v)
                queue.append(v)
    projections = Counter(x[0] for x in seen)
    require(len(seen) == 4096 and len(projections) == 2048, "action images")
    require(set(projections.values()) == {2}, "projection fibers")
    require(2**21 // len(seen) == 32 * 4 * 4, "kernel order")
    print("Orders of images on D^8 and on N:", len(projections), len(seen))
    print("Kernel order on N:", 2**21 // len(seen))


if __name__ == "__main__":
    check_delta()
    check_blocks()
    check_wreath()
    print("PASS")
