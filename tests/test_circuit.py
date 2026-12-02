# -*- coding: utf-8 -*-
"""Tests for the LIF neuron, population, and state dynamics.

No model weights or network access required. Run with: pytest tests/
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from circuit import Population
from lif import LIF
from state import EmotionState


class TestLIF:
    def test_neuron_fires_above_threshold(self):
        n = LIF(base_threshold=1.0, decay=0.0)
        assert n.step(1.5) == 1

    def test_neuron_silent_below_threshold(self):
        n = LIF(base_threshold=1.0, decay=0.0)
        assert n.step(0.5) == 0

    def test_threshold_rises_with_arousal(self):
        n = LIF(base_threshold=1.0)
        assert n.threshold(0.0, 0.8) > n.threshold(0.0, 0.0)

    def test_threshold_falls_with_valence(self):
        n = LIF(base_threshold=1.0)
        assert n.threshold(0.6, 0.0) < n.threshold(0.0, 0.0)

    def test_accumulates_with_decay(self):
        n = LIF(base_threshold=1.0, decay=0.9)
        # Two sub-threshold inputs can combine to fire
        assert n.step(0.6) == 0
        assert n.step(0.6) == 1


class TestPopulation:
    def test_deterministic_with_seed(self):
        a = Population(n=10, seed=1)
        b = Population(n=10, seed=1)
        toks = [1, 2, 3]
        assert a.total_spikes(toks) == b.total_spikes(toks)

    def test_negative_arousal_reduces_spikes(self):
        p = Population(n=20, seed=2)
        toks = [1, 2, 3, 4] * 100
        neutral = p.total_spikes(toks, 0.0, 0.0)
        tense = p.total_spikes(toks, -0.6, 0.8)
        assert tense < neutral, "negative valence + arousal should suppress firing"

    def test_per_neuron_counts_have_length_n(self):
        p = Population(n=15, seed=3)
        counts = p.run([1, 2, 3])
        assert len(counts) == 15


class TestEmotionState:
    def test_decays_toward_neutral(self):
        st = EmotionState(valence=0.8, arousal=0.8,
                          valence_decay=0.5, arousal_decay=0.5,
                          surprise_gain=0.0, sentiment_gain=0.0)
        v0, a0 = st.v, st.a
        st.update(0.0, 0.0)
        assert st.v < v0 and st.a < a0

    def test_accumulates_negative(self):
        st = EmotionState(valence=0.0, arousal=0.0,
                          valence_decay=0.9, arousal_decay=0.9,
                          sentiment_gain=0.5, surprise_gain=0.3)
        st.update(-1.0, 0.0)
        first = st.v
        st.update(-1.0, 0.0)
        assert st.v < first, "repeated negative input should accumulate"

    def test_state_is_bounded(self):
        st = EmotionState()
        for _ in range(50):
            st.update(-1.0, 1.0)
        assert -1.0 <= st.v <= 1.0
        assert 0.0 <= st.a <= 1.0

    def test_history_recorded(self):
        st = EmotionState()
        st.update(0.5, 0.2)
        st.update(-0.5, 0.5)
        assert len(st.history) == 2
