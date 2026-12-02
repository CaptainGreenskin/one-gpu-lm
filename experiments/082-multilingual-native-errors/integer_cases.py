"""Generate the independent exact-integer inputs and expected values for four training modules."""
from itertools import product
from math import isqrt


def queen_count(n):
    def count(row, columns, left, right):
        if row == n:
            return 1
        return sum(
            count(row + 1, columns | {column}, left | {row - column}, right | {row + column})
            for column in range(n)
            if column not in columns and row - column not in left and row + column not in right
        )
    return count(0, set(), set(), set())


def cases():
    queens = [([n], queen_count(n)) for n in range(12)]
    fib = [0, 1]
    for _ in range(2, 81):
        fib.append(fib[-1] + fib[-2])
    sums = [([i, j], sum(fib[i:j + 1])) for j in range(81) for i in range(j + 1)]
    divisions = []
    for p in (2, 3, 5, 7, 11, 101, 2147483647):
        inputs = sorted({0, 1, 2, 3, p - 1, p, p + 1, 2 * p, 2**64 - 1})
        for a, b in product(inputs, repeat=2):
            expected = 0 if b % p == 0 else (a * pow(b, -1, p)) % p
            divisions.append(([a, b, p], expected))
    inverses = []
    for m in range(1, 33):
        prime = m > 1 and all(m % i for i in range(2, isqrt(m) + 1))
        for a in range(-7, 12):
            if prime and a and a % m == 0:
                continue
            expected = next((i for i in range(m) if a * i % m == 1), -1) if prime and a else -1
            inverses.append(([a, m], expected))
    return {'2': queens, '6': divisions, '11': sums, '15': inverses}


if __name__ == "__main__":
    import json
    print(json.dumps(cases(), separators=(",", ":")))
