"""Number formatting of JANA's fixed-column files (m40, m42, ...)."""
import math


def jana9(value: float) -> str:
    """Number in a 9 character field as JANA writes it: a leading blank for positive numbers and as many
    decimals as fit (1.35 -> ' 1.350000', -57.766 -> '-57.76600', 2321.388 -> ' 2321.388')."""
    v = float(value)
    if abs(v) < 1.00001:
        decimals = 6
    else:
        decimals = max(0, 7 - int(math.ceil(math.log10(abs(v)))))
    text = f"{v:9.{decimals}f}"
    if len(text) > 9:
        raise ValueError(f"{value} does not fit into 9 characters")
    return text
