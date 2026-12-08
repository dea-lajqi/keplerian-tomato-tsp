# Algoritmet

| Instanca | Ekzekutimi nga rrënja | Implementimi i kërkimit |
|---|---|---|
| Easy | `python algorithms/easy.py --seconds 5` | [Timed Subset Composition](core/easy_subset_composition/) |
| Medium | `python algorithms/medium.py --seconds 5` | [Joint Partition Grid](core/medium_ordered_merge/) |
| Hard | `python algorithms/hard.py --seconds 20` | [Joint Clock Refinement](core/hard_solver/) |

Këto tri hyrje ekzekutojnë algoritmet ekzistuese nga rekordet e validuara. Nuk janë implementime të pavarura të algoritmeve dhe nuk garantojnë përmirësim në një kërkim të shkurtër. Për validim përdor `--mode validate --require-strict`; për parametrat e tjerë `--help`. Kodi i përbashkët, evaluatorët dhe eksperimentet e përzgjedhura ruhen në `core/`. Shih [dokumentimin e launcher-it](core/docs/LAUNCHER.md) dhe [README kryesor](../README.md).
