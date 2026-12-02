"""The JSON edit API shared by fix.py and write.py: the ONLY way weights change outside train.py.

{"edits": [{"param": "W1|b1|W2|b2", "index": [i, j] or [i], "value": float}, ...], "rationale": "..."}
"""
from __future__ import annotations

import json
import math
import re

import numpy as np

from model import N_PARAMS, PARAM_SHAPES, param_label

MAX_EDITS = 150
MAX_ABS = 50.0

EDIT_API = f"""\
EDIT API — answer ONLY with JSON, no prose outside it:
{{"edits": [{{"param": "W1|b1|W2|b2", "index": [i, j] or [i], "value": float}}, ...], "rationale": "..."}}
- At most {MAX_EDITS} edits. Each edit SETS one parameter to "value" (it is not added). |value| <= {MAX_ABS:g}.
- W1 index [h, input] with h in 0..15 and input = channel*49 + row*7 + col (target channel 0, obstacle channel 1).
  Example: W1[h5][obstacle r2 c3] is {{"param": "W1", "index": [5, 66]}} because 49 + 2*7 + 3 = 66.
- b1 index [h]. W2 index [action, h] with action 0 stay, 1 up, 2 down, 3 left, 4 right. b2 index [action].
"""


class EditError(ValueError):
    pass


def parse(text: str) -> tuple[list[dict], str]:
    t = re.sub(r"```(?:json)?", "", text)
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        raise EditError("no JSON object found")
    try:
        obj = json.loads(t[start:end + 1])
    except json.JSONDecodeError as e:
        raise EditError(f"invalid JSON: {e}") from None
    if not isinstance(obj, dict) or not isinstance(obj.get("edits"), list):
        raise EditError('top level must be {"edits": [...], "rationale": "..."}')
    edits = obj["edits"]
    if len(edits) > MAX_EDITS:
        raise EditError(f"{len(edits)} edits > limit {MAX_EDITS}")
    clean = []
    for n, e in enumerate(edits):
        if not isinstance(e, dict):
            raise EditError(f"edit {n} is not an object")
        p, idx, v = e.get("param"), e.get("index"), e.get("value")
        if p not in PARAM_SHAPES:
            raise EditError(f"edit {n}: unknown param {p!r}")
        shape = PARAM_SHAPES[p]
        if not isinstance(idx, list) or len(idx) != len(shape) or not all(isinstance(i, int) for i in idx):
            raise EditError(f"edit {n}: {p} needs an integer index of length {len(shape)}, got {idx!r}")
        if not all(0 <= i < s for i, s in zip(idx, shape)):
            raise EditError(f"edit {n}: index {idx} out of range for {p}{list(shape)}")
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or abs(v) > MAX_ABS:
            raise EditError(f"edit {n}: value must be a finite number with |value| <= {MAX_ABS:g}, got {v!r}")
        clean.append({"param": p, "index": idx, "value": float(v)})
    return clean, str(obj.get("rationale", ""))


def apply(params: dict[str, np.ndarray], edits: list[dict]):
    """Returns (new_params, changes). Later edits of the same weight win."""
    new = {k: v.copy() for k, v in params.items()}
    for e in edits:
        new[e["param"]][tuple(e["index"])] = e["value"]
    changes = []
    for k in new:
        for idx in zip(*np.nonzero(new[k] != params[k])):
            idx = tuple(int(i) for i in idx)
            changes.append((k, idx, float(params[k][idx]), float(new[k][idx])))
    return new, changes


def describe(changes, limit: int | None = None) -> str:
    lines = [f"  {param_label(k, idx):34s} {old:+7.3f} -> {new:+7.3f}" for k, idx, old, new in changes]
    if limit is not None and len(lines) > limit:
        lines = lines[:limit] + [f"  ... and {len(lines) - limit} more"]
    return "\n".join(lines)


def pct_changed(changes) -> float:
    return 100.0 * len(changes) / N_PARAMS
