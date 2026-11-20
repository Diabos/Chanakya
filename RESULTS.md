# CHANAKYA Results

Every figure below is generated from the experiment artifacts. Regenerate with `python experiments/run_all.py --stage docs`.

_This file is generated from `experiments/experiment_manifest.json` by `experiments/docgen.py`. Edit the artifacts, not this file._

<!-- BEGIN GENERATED: benchmark_table -->
| Split | Train | Val | Test | Top-1 % | Top-3 % | Top-5 % | CE loss | ECE |
|---|---|---|---|---|---|---|---|---|
| Random Split (80/10/10) | 6,654 | 831 | 833 | 46.94 | 85.71 | 93.52 | 1.4185 | 0.0959 |
| Playbook-Held-Out Split (Unseen Threat Profiles) | 5,823 | 831 | 1,664 | 15.99 | 27.88 | 34.13 | 4.0569 | 0.0849 |
| Sequence-Held-Out Split (Strictly Prefix-Disjoint) | 6,677 | 422 | 1,219 | 23.79 | 54.31 | 66.69 | 2.7623 | 0.2045 |
<!-- END GENERATED: benchmark_table -->

<!-- BEGIN GENERATED: dataset_table -->
| Dataset | Samples | Provenance | Role |
|---|---|---|---|
| CHANAKYA-SYN | 8,318 | CONTROLLED_SIMULATION | Controlled ablation benchmark. Not real-world evidence. |
| CHANAKYA-ATT&CK | 4,171 | CONTROLLED_SIMULATION | Sequences built from real, cited ATT&CK `uses` edges; the ordering is analyst-constructed, so it is not an observed intrusion timeline. |
| CHANAKYA-DCF-SIM | 9,883 | CONTROLLED_SIMULATION | Defense-conditioned mappings. No qualifying REAL_OBSERVED record: no public source links a timestamped defender action to later attacker behaviour. |
<!-- END GENERATED: dataset_table -->

<!-- BEGIN GENERATED: research_table -->
| Model | Family | Top-1 % | Top-3 % | Top-5 % | NLL | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Markov (n-gram + backoff) | sequential, statistical | 30.43 | 48.26 | 50.87 | 3.8573 | 0.9021 | 0.1285 |
| GRU | sequential, neural | 29.57 | 53.91 | 68.70 | 2.7632 | 0.8503 | 0.1111 |
| CHANAKYA (ATT&CK-evidence BiLSTM, defense_id=0) | specialist | 24.35 | 53.48 | 68.70 | 2.8016 | 0.8333 | 0.0894 |
| TIE-style (non-sequential experts) | non-sequential, learned | 24.35 | 44.35 | 51.30 | 3.7983 | 0.9184 | 0.1255 |
| Most-Frequent | non-sequential, non-learned | 3.04 | 6.09 | 10.43 | 4.8365 | 0.9903 | 0.0024 |

Temporal split: train ≤ 2023 (3,111 samples), validation ≤ 2025 (830), test (230). Actor overlap train/test: 0.
<!-- END GENERATED: research_table -->

<!-- BEGIN GENERATED: conformal_table -->
| Target coverage | Empirical | Gap | Mean set size | Median |
|---|---|---|---|---|
| 0.99 | 0.9913 | +0.0013 | 140.3 | 141 |
| 0.95 | 0.9435 | -0.0065 | 44.8 | 45 |
| 0.90 | 0.9087 | +0.0087 | 25.0 | 22 |
| 0.80 | 0.8348 | +0.0348 | 13.6 | 10 |

Calibrated on 830 validation (2024-2025) records, evaluated on 230 untouched test (2026) records. AURC 0.6831; at 90% coverage the selective risk is 0.7368.
<!-- END GENERATED: conformal_table -->

<!-- BEGIN GENERATED: path_table -->
Input sequence: `T1078 -> T1087 -> T1018`, horizon 3, beam width 4.

| Rank | Baseline path | P | Path under defense | P |
|---|---|---|---|---|
| 1 | `T1090 -> T1105 -> T1102` | 0.00106 | `T1090 -> T1105 -> T1095` | 0.00159 |
| 2 | `T1090 -> T1105 -> T1095` | 0.000948 | `T1105 -> T1095 -> T1078` | 0.00119 |
| 3 | `T1021 -> T1027 -> T1036` | 0.000649 | `T1090 -> T1105 -> T1078` | 0.001046 |
| 4 | `T1105 -> T1027 -> T1133` | 0.000453 | `T1105 -> T1078 -> T1090` | 0.000917 |

P is the absolute model probability of the path. The two columns are **independent rankings**, not a before/after pair: a row is only a before/after comparison when the two technique sequences are identical. `cumulative_probability` is the beam-renormalised share and is reported separately in the artifacts; pruned mass is absolute, not renormalised.

The beam retains 0.003109 of the probability mass (pruned: 0.996891, mean step entropy 3.1827 nats). Paths outside the beam carry most of the probability, so the absolute P column is the one to read; the renormalised shares exaggerate the ranking.

Top path displaced: **True**. Comparing only paths present in both rankings (1 of 3 defense paths newly appear and 3 vanish), 0 became less likely and 1 more likely. Probability mass is conserved to 9e-08 (Σ ΔP = 3e-08).
<!-- END GENERATED: path_table -->

<!-- BEGIN GENERATED: faithfulness_table -->
| Explanation | Expected | Faithfulness | Min ΔP cited | Flagged factors |
|---|---|---|---|---|
| cites every observed technique | faithful | 1.000 | min 0.0615 | - |
| cites only T1078, the least influential observation | faithful | 1.000 | min 0.0615 | - |
| cites T1489, which was never observed in this incident | unfaithful (hallucinated factor) | 0.000 | not measurable | T1489 |

ΔP is the change in the target technique's probability when a cited observation is ablated. A cited factor is flagged when ΔP < 0.01. Factors that were never observed cannot be ablated and are always flagged.
<!-- END GENERATED: faithfulness_table -->
