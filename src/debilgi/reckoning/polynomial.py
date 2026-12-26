"""Small exact certificate for affine/quadratic equations, not sample fitting.

Coefficients are ordered constant, x, x² over Fraction. This formal extension
can overapproximate partial native heap operations; callers must verify every
candidate against the original native expression/domain. Unsupported degree,
coefficient bounds, division by a variable and irrational/infinite roots give
None, not a statement that an equation has no solutions.
"""
from fractions import Fraction
from math import isqrt

Polynomial = tuple[Fraction, ...]
_BITS = 4096


def _normal(values) -> Polynomial | None:
    values = list(values)
    while len(values) > 1 and not values[-1]:
        values.pop()
    if not values or len(values) > 3 or any(max(x.numerator.bit_length(), x.denominator.bit_length()) > _BITS
                                            for x in values):
        return None
    return tuple(values)


def constant(value) -> Polynomial | None:
    if type(value) not in (int, Fraction):
        return None
    return _normal((Fraction(value),))


VARIABLE = (Fraction(0), Fraction(1))


def add(a: Polynomial, b: Polynomial, *, subtract=False) -> Polynomial | None:
    return _normal((a[i] if i < len(a) else Fraction(0)) +
                   (-1 if subtract else 1) * (b[i] if i < len(b) else Fraction(0))
                   for i in range(max(len(a), len(b))))


def multiply(a: Polynomial, b: Polynomial) -> Polynomial | None:
    values = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            values[i+j] += x * y
    return _normal(values)


def divide(a: Polynomial, b: Polynomial) -> Polynomial | None:
    return _normal(x / b[0] for x in a) if len(b) == 1 and b[0] else None


def power(a: Polynomial, b: Polynomial) -> Polynomial | None:
    if len(b) != 1 or b[0].denominator != 1 or abs(b[0]) > 64:
        return None
    n = int(b[0])
    if len(a) == 1:
        x = a[0]
        # Bound intermediate exact integer size before exponentiation. This
        # is unsupported work, never a claim of mathematical undefinedness.
        if (not x and n < 0) or max(x.numerator.bit_length(), x.denominator.bit_length()) * abs(n) > _BITS:
            return None
        return constant(x ** n)
    if n < 0 or (len(a)-1) * n > 2:
        return None
    result = constant(1)
    for _ in range(n):
        result = multiply(result, a)
        if result is None:
            return None
    return result


def roots(poly: Polynomial) -> set[Fraction] | None:
    """All representable real roots of degree <=2, or unsupported/indefinite.

    An empty set is an actual proof of no real root for a nonzero constant
    or negative discriminant. Irrational roots aren't silently discarded.
    """
    if len(poly) == 1:
        return set() if poly[0] else None
    if len(poly) == 2:
        return {-poly[0] / poly[1]}
    c, b, a = poly
    disc = b*b - 4*a*c
    if disc < 0:
        return set()
    n, d = isqrt(disc.numerator), isqrt(disc.denominator)
    if n*n != disc.numerator or d*d != disc.denominator:
        return None
    root = Fraction(n, d)
    return {(-b-root)/(2*a), (-b+root)/(2*a)}
