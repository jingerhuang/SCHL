"""Well-name anonymisation helper.

The real well names of the field data are confidential.  The mapping table used
for the manuscript (real name -> X1, X2, ...) is therefore not distributed.
This default implementation reproduces the same interface, assigns stable
anonymous labels ``X1..Xn`` in order of first appearance, and leaves names of
simulated records untouched (they follow the ``<lithology>_<fluid>[...]``
convention and are not confidential).

If you have your own mapping, replace :func:`build_alias` with it; the rest of
the code base only calls ``build_alias(names)`` and ``alias(name, table)``.
"""
from __future__ import annotations

import re

_SIM_NAME = re.compile(
    r"^(砂岩|泥岩|煤岩|玄武岩|白云岩|石灰岩|页岩|花岗岩|灰岩|石英砂|砾岩)_"
)


def build_alias(names):
    """Return a mapping ``{name: alias}`` for the given names."""
    table = {}
    n_anon = 0
    for name in names:
        if name in table:
            continue
        if _SIM_NAME.match(str(name)):
            table[name] = name
        else:
            n_anon += 1
            table[name] = f"X{n_anon}"
    return table


def alias(name, table):
    """Return the anonymised label of ``name`` (unchanged if not in ``table``)."""
    return table.get(name, name)


_DIRECTION_SUFFIX = re.compile(r"_(?:主方向|副方向)_\d+$")


def short_name(name):
    """Strip the direction/repetition suffix (e.g. ``_主方向_0``) from a record name."""
    return _DIRECTION_SUFFIX.sub("", str(name))
