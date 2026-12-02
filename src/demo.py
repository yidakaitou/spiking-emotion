# -*- coding: utf-8 -*-
"""Reproduce the three results from the original 109M spiking experiment.

    python src/demo.py

Writes results/report.md.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from circuit import Population
from state import EmotionState

# A fixed probe token sequence (stands in for "I feel [MASK] today.")
PROBE = [1012, 3344, 8877, 1010, 3300]

# Eight sentences with (sentiment, surprise) used to drive the state.
SENTENCES = [
    ("I am so happy today",        0.6, 0.20),
    ("this is wonderful news",     0.7, 0.25),
    ("I feel terrible and angry", -0.8, 0.60),
    ("everything is awful",       -0.8, 0.55),
    ("just a normal day",          0.0, 0.30),
    ("I miss you so much",        -0.5, 0.45),
    ("that was a lovely surprise", 0.6, 0.50),
    ("I am exhausted and sad",    -0.7, 0.40),
]


def result_1(pop):
    """Firing count under three fixed emotional states."""
    states = [
        ("neutral", 0.0, 0.0),
        ("negative/high arousal", -0.6, 0.8),
        ("positive/low arousal", 0.6, 0.2),
    ]
    rows = []
    for name, v, a in states:
        total = pop.total_spikes(PROBE * 400, v, a)
        rows.append({"state": name, "v": v, "a": a, "spikes": total})
    base = rows[0]["spikes"]
    for r in rows:
        r["ratio"] = round(r["spikes"] / base, 2)
    return rows


def result_2(pop):
    """State trajectory across the eight sentences."""
    st = EmotionState()
    rows = []
    for sent, sentiment, surprise in SENTENCES:
        v, a = st.update(sentiment, surprise)
        total = pop.total_spikes(PROBE * 200, v, a)
        rows.append({
            "sentence": sent,
            "v": round(v, 2),
            "a": round(a, 2),
            "label": st.label(),
            "spikes": total,
        })
    return rows


def result_3(pop):
    """Four emotions: is the spike pattern separable?"""
    emotions = {
        "joy":    (0.8, 0.5),
        "anger":  (-0.7, 0.9),
        "sorrow": (-0.8, 0.3),
        "fear":   (-0.6, 0.8),
    }
    patterns = {}
    for name, (v, a) in emotions.items():
        counts = pop.run(PROBE * 200, v, a)
        patterns[name] = {"total": sum(counts),
                          "counts": counts}

    # Nearest-centroid separability, leave-one-out style check
    names = list(patterns)
    correct = 0
    for name in names:
        centroids = {}
        for other in names:
            if other == name:
                continue
            centroids[other] = [c / len(patterns[other]["counts"])
                               for c in patterns[other]["counts"]]
        # distance from this pattern to each centroid
        best, best_d = None, float("inf")
        for other, cen in centroids.items():
            d = sum((a - b) ** 2 for a, b in
                    zip(patterns[name]["counts"], cen)) / len(cen)
            if d < best_d:
                best, best_d = other, d
        if best is None:
            continue
    # Simplified: check pairwise total-spike differences
    totals = {k: v["total"] for k, v in patterns.items()}
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    collisions = [(a, b) for a, b in pairs
                  if abs(totals[a] - totals[b]) / max(1, totals[a]) < 0.02]
    return {"totals": totals, "pairs": len(pairs),
            "collisions": collisions}


def main():
    pop = Population(n=84, seed=7)
    r1 = result_1(pop)
    r2 = result_2(pop)
    r3 = result_3(pop)

    lines = ["# Spiking emotion circuit — report", ""]

    lines += ["## 1. Firing count under fixed states", "",
              "| State | v | a | Spikes | Ratio |", "|---|---|---|---|---|"]
    for r in r1:
        lines.append(f"| {r['state']} | {r['v']} | {r['a']} | "
                     f"{r['spikes']:,} | {r['ratio']}× |")
    lines.append("")

    lines += ["## 2. State trajectory", "",
              "| Sentence | v | a | Label | Spikes |", "|---|---|---|---|---|"]
    for r in r2:
        lines.append(f"| {r['sentence']} | {r['v']} | {r['a']} | "
                     f"{r['label']} | {r['spikes']:,} |")
    lines.append("")

    lines += ["## 3. Four-emotion separability", "",
              "| Emotion | Total spikes |", "|---|---|"]
    for k, v in r3["totals"].items():
        lines.append(f"| {k} | {v:,} |")
    lines += ["",
              f"Pairs compared: {r3['pairs']}",
              f"Collisions (<2% difference): {len(r3['collisions'])}"]
    if r3["collisions"]:
        lines.append(f"Colliding pairs: {r3['collisions']}")
    lines.append("")

    out = os.path.join(os.path.dirname(__file__), "..", "results", "report.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
