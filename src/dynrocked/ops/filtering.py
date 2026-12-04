"""Filter reflections with a pandas query expression (or the old DynRock 'name low high' triplets)."""
import logging

from ..core.datasets import Dataset
from .rfactors import update_r_factors

log = logging.getLogger("dynrocked")


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def to_query(text: str) -> str:
    """'g 0 1.3  Fo 0 100'  ->  '0 <= g <= 1.3 and 0 <= Fo <= 100'  (DynRock syntax, limits may be
    given in either order). Anything else is passed on unchanged, e.g. 'DSg > 0.0025 and g < 1.3'."""
    tokens = text.split()
    if tokens and len(tokens) % 3 == 0:
        names, lows, highs = tokens[0::3], tokens[1::3], tokens[2::3]
        if all(map(_is_number, lows + highs)) and not any(map(_is_number, names)):
            terms = []
            for name, lo, hi in zip(names, lows, highs):
                if float(lo) > float(hi):
                    lo, hi = hi, lo
                terms.append(f"{lo} <= {name} <= {hi}")
            return " and ".join(terms)
    return text


def filter_reflections(ds: Dataset, where: str) -> Dataset:
    """Copy of `ds` that keeps only reflections matching `where`. Rows with NaN in a tested column
    are removed. Block and frame R factors are recomputed."""
    if ds.reflections is None:
        raise ValueError("dataset has no reflections")
    query = to_query(where)
    try:
        kept = ds.reflections.query(query)
    except Exception as exc:                       # pandas raises many different error types
        raise ValueError(f"invalid filter {where!r}: {exc}") from exc
    out = ds.copy()
    out.reflections = kept.reset_index(drop=True)
    log.info("Filter %r kept %d of %d reflections", query, len(kept), len(ds.reflections))
    return update_r_factors(out)
