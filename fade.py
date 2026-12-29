"""Fractional feature prediction. One cache belongs to one denoising run."""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def extrapolate(factors, distance, gamma):
    result = factors[0].clone()
    for k, derivative in enumerate(factors[1:], 1):
        result.add_(derivative, alpha=distance**k / math.gamma(1 + gamma * k))
    return result


class Fade:
    def __init__(self, model, mode=None, lut=None, gamma=None):
        if mode is None:
            mode = (
                "full" if model == "flux" and lut is None and gamma is None else "fade"
            )
        if gamma is not None and (
            model != "flux"
            or mode != "fade"
            or lut is not None
            or not math.isfinite(gamma)
            or gamma <= 0
        ):
            raise ValueError(
                "Use a positive fixed gamma only for FLUX prediction without a LUT"
            )
        if mode == "fade" and model == "flux" and gamma is None and lut is None:
            raise ValueError(
                "FLUX prediction requires an explicit gamma or calibrated profile"
            )
        self.gamma = gamma
        if model not in ("dit", "flux") or mode not in ("full", "fade", "profile"):
            raise ValueError("Unknown model or mode")
        self.model, self.mode = model, mode
        self.order = 4 if model == "dit" else 1
        self.warmup = 2 if model == "dit" else 3
        self.table = {}
        if mode == "fade" and gamma is None:
            path = Path(lut) if lut else Path(__file__).parent / "luts" / "dit.json"
            self.table = json.loads(path.read_text(encoding="utf8"))
            if not self.table:
                raise ValueError("Empty gamma table")
        self.factors = {}
        self.index = -1
        self.last = None
        self.hits = 0

    def advance(self):
        self.index += 1
        if self.index >= 50:
            raise ValueError("Create a new Fade instance for each 50-step trajectory")
        self.step = 49 - self.index if self.model == "dit" else self.index
        self.refresh = (
            self.index < self.warmup or (self.index - self.warmup + 1) % 6 == 0
        )
        self.compute = self.refresh or self.mode != "fade"
        if self.refresh:
            self.gap = None if self.last is None else self.step - self.last
            self.last = self.step
        self.distance = self.step - self.last

    def feature(self, layer, module, value=None):
        key = (str(layer), module)
        if self.model == "flux":
            key += ("single_stream" if module == "total" else "double_stream",)
        if self.mode == "full":
            return value
        if self.refresh:
            updated = [value]
            # FLUX starts differencing on the last warmup step.
            if self.index >= self.warmup - 1:
                for old in self.factors.get(key, ())[: self.order]:
                    updated.append((updated[-1] - old) / self.gap)
            self.factors[key] = updated
            return value

        factors = self.factors[key]
        if self.mode == "profile":
            node = self.table
            for part in key:
                node = node.setdefault(part, {})
            target = value.float()
            errors = []
            for i in range(1, 31 if self.model == "dit" else 51):
                pred = extrapolate(factors, self.distance, i / 10)
                errors.append(
                    1 - F.cosine_similarity(pred.float(), target, dim=-1).mean()
                )
            best = torch.stack(errors).argmin().item()
            node[str(self.step)] = {"gamma": (best + 1) / 10}
            return value

        if self.gamma is not None:
            return extrapolate(factors, self.distance, 1.1 * self.gamma)
        node = self.table
        for part in (*key, str(self.step)):
            node = node.get(part, {})
        if "gamma" not in node:
            raise KeyError(f"Missing gamma for {key} at step {self.step}")
        self.hits += 1
        gamma = float(node["gamma"])
        if not math.isfinite(gamma) or gamma <= 0:
            raise ValueError(f"Invalid gamma for {key} at {self.step}")
        if self.model == "dit":
            return extrapolate(factors, 1.05 * self.distance, gamma)
        return extrapolate(factors, self.distance, 1.1 * gamma)

    def finish(self, output):
        if self.index != 49:
            raise RuntimeError("Expected 50 model calls")
        if self.mode == "profile":
            Path(output).write_text(json.dumps(self.table, indent=2), encoding="utf8")
        if self.hits:
            print(f"LUT hits: {self.hits}")
        self.factors.clear()
