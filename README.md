# Spiking Emotion Circuit

A minimal, dependency-free reimplementation of a spiking-network emotion mechanism: **a two-dimensional emotional state (valence, arousal) that modulates LIF firing thresholds, so the same input produces different spike counts depending on the state.**

The original experiment ran on a 109M spiking BERT (`hamingsi/SpikingLM`, 84 LIF nodes). This repository reimplements the *mechanism* in ~200 lines of numpy so the behaviour can be exercised without the weights.

**What this reproduces:** the mechanism (state → threshold → firing rate) and the state's momentum across inputs.
**What this does not reproduce:** the original's finding that four emotions are *not* separable in spike space. See [Differences from the original](#differences-from-the-original).

---

## What the experiment asked

Can a continuous emotional state be coupled into a spiking network such that:

1. The network's firing pattern changes with the emotional state?
2. The state evolves across a sequence of inputs (momentum, not one-shot labels)?
3. Different emotional states produce *distinguishable* spiking patterns?

Answers here: **1 yes, 2 yes, 3 yes in this simplified model — which disagrees with the original (see below).**

---

## Mechanism

Each LIF neuron has a base threshold. Emotion modulates it:

```
threshold_i = base_i × (1 − 0.6·v + 0.6·a)
```

where `v ∈ [-1, 1]` is valence and `a ∈ [0, 1]` is arousal.

- High valence → lower threshold → more spikes
- High arousal → higher threshold → suppressed firing

The state is updated from the input's sentiment and surprise, then decays:

```
v ← v·decay_v + sentiment·gain
a ← a·decay_a + surprise·gain
```

---

## Results (this implementation)

Run `python src/demo.py` to regenerate.

### 1. Firing count depends on state

| State | v | a | Spikes | Ratio |
|---|---|---|---|---|
| Neutral | 0.0 | 0.0 | 167,759 | 1.00× |
| Negative valence, high arousal | −0.6 | 0.8 | **123,386** | **0.74×** |
| Positive valence, low arousal | 0.6 | 0.2 | 167,976 | 1.00× |

**Negative valence + high arousal suppresses firing by 26%.** Positive valence has almost no effect because the neutral baseline is already near saturation — an artifact of this simplified circuit (see below).

### 2. State has momentum

Reading eight sentences in order:

| Sentence | v | a | Label | Spikes |
|---|---|---|---|---|
| I am so happy today | 0.30 | 0.03 | positive | 83,962 |
| this is wonderful news | 0.56 | 0.06 | positive | 83,988 |
| I feel terrible and angry | −0.01 | 0.14 | neutral | 83,045 |
| everything is awful | −0.41 | 0.20 | negative | 76,536 |
| just a normal day | −0.28 | 0.22 | negative | 78,446 |
| I miss you so much | −0.45 | 0.25 | negative | 74,774 |
| that was a lovely surprise | −0.01 | 0.29 | neutral | 81,481 |
| I am exhausted and sad | −0.36 | 0.31 | negative | 75,468 |

The state does not reset between sentences: a positive sentence raises valence, then the next negative one pulls it down without returning to zero. **This is a trajectory, not per-sentence labels.**

### 3. Four emotions are separable here

| Emotion | Total spikes |
|---|---|
| joy | 83,964 |
| anger | 57,499 |
| sorrow | 67,309 |
| fear | 61,668 |

No colliding pairs (< 2% difference).

---

## Differences from the original

This is the important part. The simplified circuit **does not** reproduce the original's negative result.

| Finding | Original (109M) | This repo |
|---|---|---|
| Negative valence + high arousal | 0.52× firing | 0.74× firing |
| Positive valence + low arousal | 1.24× firing | 1.00× firing |
| Four-emotion separability | **25% (chance)** | **separable** |

### Why the difference

The original model was a 109M-parameter, 12-layer spiking BERT with 84 LIF nodes inside a deep stack. Three things happened there that cannot happen in a single-layer population:

1. **Gain collapse.** Training 4 × 84 gain parameters against an MLM probe loss pushed the gains toward zero — the emotion-selection loss dominated the gradient, and the probe loss could not move them. The result was that all four emotions produced nearly identical spike patterns.

2. **Attention saturation.** The original found that negative valence of −0.5 was not enough to flip the argmax of `I feel [MASK] today.` because the raw probabilities (0.003 / 0.0001 / 0.012) were too low. The circuit could make the model "happier" but not "sadder."

3. **Readout capacity.** The original readout had 32 hidden neurons; 25% separability was the ceiling it reached, close to chance for 4 classes.

**A single-layer LIF population has none of these bottlenecks** — every neuron sees the same input, and different (v, a) pairs produce different thresholds, hence different counts. That is why the simplified version separates the emotions.

**The simplified repo therefore demonstrates the mechanism, not the failure.** The failure is a property of the deep network's training dynamics, not of the coupling idea itself.

---

## What this shows

- Coupling a continuous state into spiking thresholds **works as a mechanism** — firing counts change measurably with the state.
- The state **accumulates** across inputs, which is what makes it feel like a mood rather than a label.
- **The mechanism working does not imply the representation is useful.** The original's 25% separability shows that a working mechanism can still produce a useless readout — and this repo shows that a *simplified* circuit hides that failure by removing the bottlenecks that caused it.

That second point is the reason to publish a reproduction that disagrees: it locates the failure in the training dynamics rather than the idea.

---

## Repository layout

```
spiking-emotion/
├── README.md
├── requirements.txt
├── src/
│   ├── lif.py          # leaky integrate-and-fire neuron
│   ├── circuit.py      # population with emotion-modulated thresholds
│   ├── state.py        # valence/arousal dynamics
│   └── demo.py         # reproduces the results above
├── tests/
│   └── test_circuit.py
└── results/
    └── report.md       # generated by demo.py
```

---

## Running it

```bash
pip install -r requirements.txt

python src/demo.py          # regenerates results/report.md
pytest tests/               # unit tests, no model required
```

numpy-only.

---

## Limitations

- This is a **mechanism reproduction**, not the 109M model. Spike counts are simulated, not measured.
- The sentiment/surprise values in `demo.py` are a small hand-built table, not a trained encoder.
- The original's four-class separability result (25%) is reported in the README but **not reproduced** — see the section above.
- Positive valence has no visible effect here because the neutral baseline is near saturation; the original showed a 1.24× increase.

---

## What this project demonstrates

- Reading a spiking-network result and reimplementing the mechanism well enough to isolate which claim it does and does not support.
- Recognizing when a simplified reproduction **contradicts** the original, and reporting the discrepancy instead of tuning parameters until the numbers matched.
- Separating "the mechanism works" from "the representation is useful."

---

## License

MIT
