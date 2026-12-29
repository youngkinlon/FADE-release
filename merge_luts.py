"""Average single-trajectory FADE profiles with identical key sets."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean


def merge(nodes):
    first = nodes[0]
    if not first or any(n.keys() != first.keys() for n in nodes):
        raise ValueError(
            "Profiles have different or empty keys. Use the same model and schedule."
        )
    if "gamma" in first:
        values = [float(n["gamma"]) for n in nodes]
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("Expected positive finite gamma")
        return {"gamma": fmean(values)}
    return {key: merge([n[key] for n in nodes]) for key in first}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = merge([json.loads(p.read_text(encoding="utf8")) for p in args.inputs])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(table, indent=2), encoding="utf8")
