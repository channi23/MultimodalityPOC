import json
import math
import random
import statistics
from itertools import combinations
from pathlib import Path

import numpy as np

from metrics import errors, latency, percent

CFG = json.loads(Path(__file__).with_name("settings.json").read_text())
PATHS = ("vita", "sarvam")


def sigmoid(z):
    return 1 / (1 + math.exp(-max(-60, min(60, z))))


def logit(p):
    p = max(0.000001, min(0.999999, p))
    return math.log(p / (1 - p))


def temperature(events):
    # Convex binary cross entropy in inverse temperature.
    a, b = 0.05, 20.0
    labels = [(logit(r["raw"]), r["label"]) for r in events]
    for _ in range(40):
        mid = (a + b) / 2
        if sum(z * (sigmoid(z * mid) - y) for z, y in labels) > 0:
            b = mid
        else:
            a = mid
    return 2 / (a + b)


def ece(rows, key):
    if not rows:
        return None
    bins = [[] for _ in range(10)]
    for r in rows:
        bins[min(9, int(r[key] * 10))].append(r[key] - r["label"])
    return sum(abs(sum(b)) for b in bins) / len(rows)


def refit(pairs, previous):
    grid = (
        np.array([np.diff((-1, *cuts, 24)) - 1 for cuts in combinations(range(24), 4)])
        / 20
    )
    loss = CFG["penalty"] * np.sum((grid - previous) ** 2, axis=1)
    for r in pairs:
        diff = np.subtract(*[r["features"][p] for p in PATHS])
        loss += ((grid @ diff >= 0) != (r["winner"] == "vita")) / len(pairs)
    return grid[loss.argmin()].tolist()


def state(rows, arm):
    w = CFG["weights"]
    tau = CFG["threshold"]
    temps = dict.fromkeys(PATHS, 1.0)
    labels = {p: [] for p in PATHS}
    pairs = []
    k = 0
    if arm == "adaptive":
        for r in rows:
            if r.get("winner"):
                pairs.append(r)
                if len(pairs) % CFG["minimum_pairs"] == 0:
                    w = refit(pairs, w)
            if r["raw"] is not None:
                labels[r["path"]].append(r)
            if min(map(len, labels.values())) < CFG["minimum_labels"]:
                continue
            if r["auto"]:
                k += 1
                tau = np.clip(
                    tau + CFG["step"] / k**0.6 * (1 - r["label"] - CFG["target"]),
                    CFG["min"],
                    CFG["max"],
                ).item()
        if min(map(len, labels.values())) >= CFG["minimum_labels"]:
            temps = {p: temperature(labels[p]) for p in PATHS}
    return dict(weights=w, threshold=tau, temps=temps)


def route(rows, arm, lang, kind, private, online, compute, rng=random):
    params = state(rows, arm)
    available = []
    if compute > 0 and arm != "api-only":
        available.append("vita")
    if online and not private:
        available.append("sarvam")
    if not available:
        raise ValueError("No permitted model is available.")
    features = {}
    for p in available:
        past = [r["times"][p] for r in rows if r["kind"] == kind and p in r["times"]]
        estimate = statistics.median(past[-20:]) if past else CFG["cap_ms"] / 2
        features[p] = [
            1 if p == "vita" else float(online),
            compute if p == "vita" else 1,
            1,
            CFG["fit"][p][lang],
            -min(1, estimate / CFG["cap_ms"]),
        ]
    scores = {p: float(np.dot(params["weights"], f)) for p, f in features.items()}
    router = max(scores, key=scores.get)
    shadow = len(available) == 2 and rng.random() < CFG["shadow"]
    path = rng.choice(available) if shadow else router
    return dict(
        **params,
        arm=arm,
        kind=kind,
        lang=lang,
        features=features,
        scores=scores,
        router=router,
        shadow=shadow,
        path=path,
    )


def gate(r, raw):
    calibrated = (
        sigmoid(logit(raw) / r["temps"][r["path"]]) if raw is not None else None
    )
    r.update(
        raw=raw,
        calibrated=calibrated,
        auto=calibrated is not None and calibrated >= r["threshold"],
    )


def finish(r, event, seconds, outputs, reference):
    if event not in (("undo", "keep") if r["auto"] else ("accept", "reject")):
        raise ValueError(event)
    if event == "keep" and seconds < CFG["window_s"]:
        raise ValueError("Undo window still open")
    label = int(
        event == "accept"
        or event == "keep"
        or (event == "undo" and seconds > CFG["window_s"])
    )
    r.update(event=event, label=label, seconds=seconds)
    if r["shadow"] and reference.strip():

        def rank(p):
            err = errors(reference, outputs[p])
            return err["we" if r["kind"] == "speech" else "mismatch"], r["times"][p]

        r["winner"] = min(PATHS, key=rank)
    return r


def summary(rows):
    result = {}
    for arm in sorted({r["arm"] for r in rows}):
        group = [r for r in rows if r["arm"] == arm]
        auto = [r for r in group if r["auto"]]
        pairs = [r for r in group if r.get("winner")]
        indic = [r for r in group if r["lang"] in ("hi", "te")]
        calibration = {}
        for p in PATHS:
            valid = [r for r in group if r["path"] == p and r["raw"] is not None]
            calibration[p] = dict(
                n=len(valid), raw=ece(valid, "raw"), online=ece(valid, "calibrated")
            )
        result[arm] = dict(
            participants=len({r["participant"] for r in group}),
            requests=len(group),
            languages=sorted({r["lang"] for r in group}),
            automatic=len(auto),
            correction_pct=percent(sum(1 - r["label"] for r in auto), len(auto)),
            confirmation_pct=percent(len(group) - len(auto), len(group)),
            shadow_pairs=len(pairs),
            regret_pct=percent(
                sum(r["router"] != r["winner"] for r in pairs), len(pairs)
            ),
            indic_local_pct=percent(
                sum(r["path"] == "vita" for r in indic), len(indic)
            ),
            ece=calibration,
            final=state(group, arm),
            **latency([r["elapsed_ms"] for r in group]),
        )
    return result


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            summary(
                [
                    json.loads(line)
                    for line in Path(sys.argv[1]).read_text().splitlines()
                ]
            ),
            indent=2,
        )
    )
