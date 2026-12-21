"""Small helpers: rates with honest error bars, and saving each notebook's numbers for the final comparison."""

import json
import math

from .lens import RESULTS


def wilson(k, n, z=1.96):
    """95% interval for a rate k/n (Wilson). Returns (rate, low, high)."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, centre - half), min(1.0, centre + half)


def rate(rows, key, where=None):
    """(rate, low, high, n) of a boolean column, optionally over the rows where `where(row)` holds."""
    rows = [r for r in rows if where is None or where(r)]
    k = sum(bool(r[key]) for r in rows)
    return (*wilson(k, len(rows)), len(rows))


def fmt(r):
    """'41% (30-53%, n=87)' from a rate() tuple."""
    p, lo, hi, n = r
    if n == 0:
        return "n/a (no trials)"
    return f"{100 * p:.0f}% ({100 * lo:.0f}-{100 * hi:.0f}%, n={n})"


def save_result(name, size, obj):
    """Store obj under results/<name>.json[size]. Notebook 6 reads them all."""
    path = RESULTS / f"{name}.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[size] = obj
    path.write_text(json.dumps(data, indent=1))


def load_result(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}
