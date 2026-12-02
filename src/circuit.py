# -*- coding: utf-8 -*-
"""Population of LIF neurons with emotion-modulated thresholds.

The population is the stand-in for the 84 LIF nodes of the original 109M
model. Spike counts aggregate across neurons; the aggregate is what the
readout sees.
"""
import random

from lif import LIF


class Population:
    def __init__(self, n=84, base_threshold=1.0, decay=0.9, seed=0):
        rng = random.Random(seed)
        # Slight per-neuron variation, as in the original (thresholds 0.5-1.0)
        self.neurons = [
            LIF(base_threshold=0.5 + 0.5 * rng.random(), decay=decay)
            for _ in range(n)
        ]

    def reset(self):
        for n in self.neurons:
            n.reset()

    def current_for(self, token_id, strength=1.0):
        """Deterministic pseudo-current for a token.

        We are not running a transformer; this stands in for the activation
        a token would produce, so the *mechanism* can be exercised without
        the weights.
        """
        h = (token_id * 2654435761) % 2 ** 32
        return strength * (0.5 + (h % 1000) / 1000.0)

    def run(self, tokens, valence=0.0, arousal=0.0):
        """Feed a token sequence, return per-neuron spike counts."""
        counts = []
        for neuron in self.neurons:
            neuron.reset()
        for tok in tokens:
            current = self.current_for(tok)
            for neuron in self.neurons:
                neuron.step(current, valence, arousal)
        return [neuron.spikes for neuron in self.neurons]

    def total_spikes(self, tokens, valence=0.0, arousal=0.0):
        return sum(self.run(tokens, valence, arousal))


