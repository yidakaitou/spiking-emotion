# -*- coding: utf-8 -*-
"""Emotional state dynamics: valence, arousal, momentum, decay.

The state is not a per-sentence label. It accumulates across inputs and
decays toward neutral. That is what makes it a mood rather than a tag.
"""
import math


class EmotionState:
    def __init__(self, valence=0.0, arousal=0.0,
                 valence_decay=0.7, arousal_decay=0.85,
                 surprise_gain=0.15, sentiment_gain=0.5):
        self.v = valence
        self.a = arousal
        self.valence_decay = valence_decay
        self.arousal_decay = arousal_decay
        self.surprise_gain = surprise_gain
        self.sentiment_gain = sentiment_gain
        self.history = []

    def update(self, sentiment, surprise):
        """Advance the state by one input.

        sentiment: -1..1 (how negative the sentence is)
        surprise:  0..1  (prediction entropy, normalised)
        """
        self.v = self.v * self.valence_decay + sentiment * self.sentiment_gain
        self.a = self.a * self.arousal_decay + surprise * self.surprise_gain
        self.v = max(-1.0, min(1.0, self.v))
        self.a = max(0.0, min(1.0, self.a))
        self.history.append((round(self.v, 3), round(self.a, 3)))
        return self.v, self.a

    def label(self):
        """Coarse label for reporting, not a model output."""
        if self.a > 0.7 and self.v < -0.1:
            return "tense"
        if self.v > 0.2:
            return "positive"
        if self.v < -0.2:
            return "negative"
        return "neutral"


def entropy_to_surprise(probs):
    """Normalised entropy in [0,1], used as the surprise signal."""
    probs = [p for p in probs if p > 0]
    if not probs:
        return 0.0
    H = -sum(p * math.log(p) for p in probs)
    max_H = math.log(len(probs))
    return H / max_H if max_H > 0 else 0.0
