# Spiking emotion circuit — report

## 1. Firing count under fixed states

| State | v | a | Spikes | Ratio |
|---|---|---|---|---|
| neutral | 0.0 | 0.0 | 167,759 | 1.0× |
| negative/high arousal | -0.6 | 0.8 | 123,386 | 0.74× |
| positive/low arousal | 0.6 | 0.2 | 167,976 | 1.0× |

## 2. State trajectory

| Sentence | v | a | Label | Spikes |
|---|---|---|---|---|
| I am so happy today | 0.3 | 0.03 | positive | 83,962 |
| this is wonderful news | 0.56 | 0.06 | positive | 83,988 |
| I feel terrible and angry | -0.01 | 0.14 | neutral | 83,045 |
| everything is awful | -0.41 | 0.2 | negative | 76,536 |
| just a normal day | -0.28 | 0.22 | negative | 78,446 |
| I miss you so much | -0.45 | 0.25 | negative | 74,774 |
| that was a lovely surprise | -0.01 | 0.29 | neutral | 81,481 |
| I am exhausted and sad | -0.36 | 0.31 | negative | 75,468 |

## 3. Four-emotion separability

| Emotion | Total spikes |
|---|---|
| joy | 83,964 |
| anger | 57,499 |
| sorrow | 67,309 |
| fear | 61,668 |

Pairs compared: 6
Collisions (<2% difference): 0

