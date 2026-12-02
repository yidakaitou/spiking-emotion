# -*- coding: utf-8 -*-
"""Leaky integrate-and-fire neuron with a modifiable threshold.

The threshold is the hook the emotion circuit plugs into: emotion changes it,
the threshold changes how often the neuron fires.
"""


class LIF:
    """Single LIF neuron, integer spike output per step.

    Dynamics:
        v = v * decay + input
        if v >= threshold: v -= threshold; spike = 1
    """

    def __init__(self, base_threshold=1.0, decay=0.9):
        self.base_threshold = base_threshold
        self.decay = decay
        self.v = 0.0
        self.spikes = 0

    def reset(self):
        self.v = 0.0
        self.spikes = 0

    def threshold(self, valence=0.0, arousal=0.0):
        """Emotion-modulated threshold.

        High valence lowers the threshold (easier to fire).
        High arousal raises it (suppresses firing).
        """
        return self.base_threshold * (1.0 - 0.6 * valence + 0.6 * arousal)

    def step(self, current, valence=0.0, arousal=0.0):
        self.v = self.v * self.decay + current
        th = self.threshold(valence, arousal)
        if self.v >= th:
            self.v -= th
            self.spikes += 1
            return 1
        return 0

    def run(self, currents, valence=0.0, arousal=0.0):
        """Run over a sequence of input currents. Returns total spikes."""
        total = 0
        for c in currents:
            total += self.step(c, valence, arousal)
        return total

