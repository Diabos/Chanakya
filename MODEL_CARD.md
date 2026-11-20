# Model Card: CHANAKYA-DCF (Defense-Conditioned Forecasting Model)

## Model Overview
- **Model Name:** CHANAKYA-DCF
- **Version:** 1.0.0
- **Model Type:** Bidirectional Long Short-Term Memory (BiLSTM) Sequence Forecasting Network with Defense Conditioning
- **Framework:** PyTorch (>=2.0.0)
- **Primary Task:** Probabilistic next-technique adversary forecasting conditioned on observed MITRE ATT&CK sequences and D3FEND defensive interventions.
- **Repository:** BTech CSE Major Project — CHANAKYA Cyber-Adversary Forecasting System
- **Authoritative Experiment Manifest:** `experiments/experiment_manifest.json`
- **Checkpoints:** `models/chanakya_dcf.pt`, `models/chanakya_dcf_playbook_held_out.pt`, `models/chanakya_dcf_sequence_held_out.pt`

> **Data provenance (read first):** The evaluation corpus is a **synthetic ATT&CK-aligned sequence benchmark with real CTI provenance references**. Sequences are generated from hand-authored threat-playbook templates; CISA/Mandiant/FBI advisory references are attached as provenance metadata. No ground-truth attack sequence has been extracted from a real CTI report. All numbers below therefore measure performance on synthetic data and must not be read as real-world forecasting accuracy. See *Scientific Limitations*.

The repository additionally provides `data/cyote_insights_eval.json` as a
**separate public incident-reconstruction evaluation corpus**. It is converted
from idaholab/Insights and carries `PUBLIC_INCIDENT_RECONSTRUCTION` provenance.
It is not raw telemetry, is not used in training, and must not be interpreted as
a `REAL_OBSERVED` evaluation of the model.

---

## Architectural Details
```
Input Sequence [T1, T2, ..., Tn] (indices 1..175, max_seq_length = 20)
       │
       ▼
Technique Embedding (176 vocab x 64 dim, padding_idx = 0)
       │
       ▼
Bidirectional LSTM (2 layers, 128 hidden units per direction, dropout = 0.3)
       │
       ▼
Hidden State Combination: [h_forward, h_backward] (256 dim)
       │
       ├─── Defense Conditioning Embedding (16 dim; 12 D3FEND defenses + null/baseline token at index 0)
       ▼
Concatenated Representation (272 dim)
       │
       ▼
Dense Linear Layer (272 -> 128) + Layer Normalization + ReLU + Dropout
       │
       ▼
Output Projection Layer (128 -> 175)
       │
       ▼
Logits Scaling by Learned Temperature T* (Post-Hoc Temperature Scaling)
       │
       ▼
Calibrated Softmax Distribution over 175 MITRE ATT&CK Techniques
```

**Verified parameter shapes** (from `models/chanakya_dcf.pt`):
`technique_embedding.weight (176, 64)` · `lstm.{weight_ih,weight_hh}_l0 (512, 64 / 512, 128)` · `lstm.*_l0_reverse` · `lstm.*_l1 (512, 256)` · `lstm.*_l1_reverse` · `defense_embedding.weight (14, 16)` · `fc1.weight (128, 272)` · `fc2.weight (175, 128)` · `layer_norm.weight (128)`

---

## Training Data & Methodology
- **Dataset:** CHANAKYA-DCF — 8,318 synthesized transition sequences, SHA-256: `4bd653258ecfbf69`
- **Scientific Framing:** Synthetic ATT&CK-aligned sequence benchmark with real CTI provenance references
- **Corpus Scope:** 175 enterprise techniques, 12 D3FEND-aligned defenses, 10 threat playbooks
- **Threat Actor Playbooks:** 10 diverse threat profiles (APT29 Espionage, FIN7 POS, LockBit Ransomware, Web App Breaches, Cloud Account Hijack, Insider Logic Bombs, Lazarus Financial Infiltration, Volt Typhoon Living-Off-The-Land, Supply Chain Poisoning, ICS/SCADA Industrial Sabotage).
- **Optimizer:** AdamW (learning rate = 1e-3, weight decay = 1e-4) with ReduceLROnPlateau scheduler.
- **Loss Function:** Cross-Entropy Loss over 175 enterprise techniques.
- **Epochs / Batch Size:** 15 epochs, batch size 64 (per model, 3 models total).
- **Post-Hoc Calibration:** Temperature scaling optimized via L-BFGS on validation logits.

### Three Independently Trained Models (Zero-Leakage Isolation)

Each benchmark below is produced by a **separate model trained from scratch** on its own training partition. No model is evaluated on data it was trained on, and no held-out test example contributes to that model's weights.

| Model | Checkpoint | Train | Val | Test | Split |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A** | `models/chanakya_dcf.pt` | 6,654 | 831 | 833 | Random 80/10/10 |
| **B** | `models/chanakya_dcf_playbook_held_out.pt` | 5,823 | 831 | 1,664 | Playbook-Held-Out |
| **C** | `models/chanakya_dcf_sequence_held_out.pt` | 6,677 | 422 | 1,219 | Root-Family / Prefix-Disjoint |

**Isolation audit (verified):**
- Model B test-sample overlap with its training set: **0**
- Model C test-prefix overlap with its training set: **0** (801 distinct test prefixes checked across all lengths)
- Historical transition-support engine sources N-gram statistics from **`data/chanakya_dcf_train.json` (training split only)** — no validation or test example informs confidence/support ratings

---

## Authoritative Quantitative Evaluation

### Model A — Random Split (80/10/10)

| Metric | Value |
| :--- | :--- |
| Test samples | 833 |
| Top-1 Accuracy | **46.94%** |
| Top-3 Accuracy | **85.71%** |
| Top-5 Accuracy | **93.52%** |
| Cross-Entropy Loss | **1.4185** |
| Calibrated Test ECE | **0.0959** |
| Calibrated Test Brier Score | **0.6378** |
| Optimal Temperature $T^*$ | **1.0445** |

*Interpretation:* On held-out samples drawn from the same synthetic distribution as training, the model's single top guess matches ground truth 46.94% of the time and the truth appears in its top-5 candidate list 93.52% of the time. Because train and test come from the same synthetic generator and partially the same playbook templates, **this figure is an in-distribution upper bound and is expected to be optimistic** relative to genuine adversary behavior.

### Model B — Playbook-Held-Out (Unseen Threat Profiles)

*Held-out profiles:* `APT29-Cloud-Hybrid-Espionage`, `Volt-Typhoon-Living-Off-The-Land`
*Validation profile:* `Lazarus-Crypto-Bank-Infiltration`

| Metric | Value |
| :--- | :--- |
| Test samples | 1,664 |
| Top-1 Accuracy | **15.99%** |
| Top-3 Accuracy | **27.88%** |
| Top-5 Accuracy | **34.13%** |
| Cross-Entropy Loss | **4.0569** |
| Calibrated Test ECE | **0.0849** |
| Calibrated Test Brier Score | **0.9366** |
| Optimal Temperature $T^*$ | **1.0714** |

*Interpretation:* When the adversary profile is entirely absent from training, accuracy degrades sharply — Top-1 falls from 46.94% to 15.99% and cross-entropy rises from 1.4185 to 4.0569 (roughly 3× worse). **The model does not generalize across threat profiles.** This is the honest headline result of the project, not a demonstration of strong generalization. Note that the low ECE (0.0849) here reflects a near-uniform, confidently-wrong predictive distribution, not useful calibration; the Brier score of 0.9366 exposes the underlying uncertainty.

### Model C — Root-Family / Prefix-Disjoint Evaluation

Samples are partitioned by **root technique family** (the first technique of the observed chain). If all test sequences begin with a given first technique, that root is excluded from training, so no sub-prefix of a test sequence of any length occurs in the training corpus.

| Metric | Value |
| :--- | :--- |
| Test samples | 1,219 (801 distinct prefixes) |
| Top-1 Accuracy | **23.79%** |
| Top-3 Accuracy | **54.31%** |
| Top-5 Accuracy | **66.69%** |
| Cross-Entropy Loss | **2.7623** |
| Calibrated Test ECE | **0.2045** |
| Calibrated Test Brier Score | **0.9212** |
| Optimal Temperature $T^*$ | **0.9506** |

*Interpretation:* Strict prefix-disjointness is enforced and verified, but accuracy still drops to 23.79% Top-1. This scheme is more restrictive than random splitting but less severe than full profile hold-out.

> **Terminology note:** Scheme C is described as **"Root-Family / Prefix-Disjoint Evaluation."** The earlier label "unseen sequences" is not used because the split is implemented by holding out root technique families, which is a materially different and stricter condition.

---

## Probability Calibration Metrics

| Scheme | $T^*$ | Val. ECE Before | Val. ECE After | Reduction | Val. Brier Before | Val. Brier After |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A — Random** | 1.0445 | 0.0827 | **0.0678** | **+18.06%** | 0.6507 | **0.6477** |
| **B — Playbook-Held-Out** | 1.0714 | 0.0380 | 0.0389 | **−2.31%** | 0.9473 | **0.9453** |
| **C — Prefix-Disjoint** | 0.9506 | 0.1473 | **0.1324** | **+10.09%** | 0.6437 | **0.6385** |

*Reported faithfully:* temperature scaling improves validation ECE for schemes A and C, but **slightly degrades it for scheme B (−2.31%)**. Brier score improves marginally in all three cases. Calibration is therefore an empirical post-processing step, not a guaranteed improvement, and calibration quality does not track forecast quality across these splits.

---

## Core Research Innovations

1. **Pure Neural Defense Conditioning:**
   Counterfactual distributions are generated directly by feeding the defense token into the neural architecture — no hand-tuned probability arithmetic:
   $$P_{\text{counterfactual}} = \text{Model}(\text{sequence}, \text{defense\_id})$$
   $$P_{\text{baseline}} = \text{Model}(\text{sequence}, 0)$$

2. **Defense Response Fingerprint (DRF):**
   Computed over the complete 175-technique distribution, ensuring strict mathematical conservation:
   $$\sum_{i=1}^{175} \Delta P(T_i) \equiv 0.0$$
   $$\text{Suppressed Mass} \equiv \text{Redistributed Mass} = \text{Total Variation Distance}$$
   $$\text{JSD}(P_{\text{baseline}} \parallel P_{\text{counterfactual}}) \in [0, 1]$$

       The reported **Intervention Sensitivity** is not defense effectiveness. It is
       defined as:
       $$S_{\text{intervention}} = \frac{\sum_{i \in M,\; \Delta P_i < 0} |\Delta P_i|}{\sum_{i,\; \Delta P_i < 0} |\Delta P_i|}$$
       where $M$ is the defense catalog's mitigated-technique set. It can be zero
       while TVD and JSD are non-zero when probability mass moves among techniques
       outside that catalog mapping.

3. **Training-Only Historical Transition Support Engine:**
   Empirical $N$-gram sequence transition validation, computed exclusively from the training partition:
   - Evaluates bigram and trigram transition frequencies in `data/chanakya_dcf_train.json`
   - Detects Out-Of-Distribution (OOD) sequences
   - Assigns meaningful support ratings: `STRONG`, `MODERATE`, `WEAK`, or `OUT-OF-DISTRIBUTION`

4. **Multi-Dimensional Stability & Uncertainty Quantification:**
   Evaluates forecast resilience under four perturbation modalities:
   - Sequence truncation (ablation)
   - Technique reordering
   - Sensor noise injection
   - Technique substitution

---

## Scientific Limitations

These limitations are material and are stated here deliberately rather than in a footnote.

1. **No dataset in this project is real-world observed evidence.** All three registered datasets are `CONTROLLED_SIMULATION`; the per-dataset table above is generated from the manifest and is authoritative. For `CHANAKYA-SYN`, sequences come from hand-authored playbook templates with CISA/Mandiant/FBI references attached as *provenance metadata*, so the pipeline is `synthetic ATT&CK sequence + real CTI reference metadata → CHANAKYA dataset`, **not** `real CTI report → extracted sequence → training data`. For `CHANAKYA-ATT&CK`, technique *membership* rests on real cited ATT&CK `uses` edges but the *ordering* inside each window is analyst-constructed (techniques sorted by kill-chain phase), because ATT&CK does not record event chronology. For `CHANAKYA-DCF-SIM`, no public source links a timestamped defender action to a later attacker behaviour, so every record is simulated. Consequently, none of the accuracies above constitute evidence of real-world forecasting performance.

2. **Degradation under distribution shift is severe.** Performance on unseen threat profiles (15.99% Top-1) and on prefix-disjoint splits (23.79% Top-1) is far below the in-distribution figure (46.94% Top-1). Any claim of strong generalization is unsupported by these results.

3. **Template memorization risk.** Because sequences derive from a bounded set of authored playbooks, in-distribution Top-1 accuracy likely reflects partially memorized template transitions rather than learned adversary behavior.

4. **The forecast is sensitive to single-observation perturbations.** The stability analyzer reports a rating of *unstable* for short prefixes such as `T1078 -> T1087`, with a maximum per-technique probability shift of ~87% when one observation is ablated. Treat near-term forecasts on very short prefixes as low-confidence, and prefer the calibrated uncertainty sets over any single ranked technique.

5. **No production validation.** The system has not been validated against operational incident data or against analyst ground truth. It is an academic prototype.

6. **Bounded taxonomy.** Coverage is limited to 175 enterprise ATT&CK techniques and 12 D3FEND-aligned mitigations. Real adversaries may use techniques outside this scope.

7. **Defense conditioning is marginal, not compositional.** A requested defense
       bundle is evaluated as separate marginal interventions against a common
       baseline. The current model accepts one defense condition per forward pass;
       it does not claim a joint forecast for multiple simultaneous defenses.

8. **Path probabilities have two mass semantics.** Beam-search paths expose a
       raw retained mass relative to the full path distribution and a conditional
       path probability normalized within the retained beam. The latter must not be
       interpreted as an absolute probability over all possible paths.

9. **Abstention is distinct from low reliability.** With no validated technique
       sequence, CHANAKYA reports `FORECAST STATUS: INSUFFICIENT EVIDENCE` and does
       not produce a ranked distribution. Weak or OOD sequences may still produce
       model scores, but are explicitly marked low reliability.

---

## Intended Use & Ethical Boundaries
- **Intended Use:** Assisting cybersecurity analysts and incident responders in triaging active attacks and modeling the preventive impact of defensive interventions before execution.
- **Prohibited Uses:**
  - Autonomous offensive exploitation or penetration testing.
  - Automated weaponization or malware generation.
  - Autonomous, unverified network-wide configuration modifications.
- **Analyst-in-the-Loop:** All outputs are probabilistic decision-support recommendations requiring human verification.

<!-- BEGIN GENERATED: benchmarks -->
| Split | Train | Val | Test | Top-1 % | Top-3 % | Top-5 % | CE loss | ECE |
|---|---|---|---|---|---|---|---|---|
| Random Split (80/10/10) | 6,654 | 831 | 833 | 46.94 | 85.71 | 93.52 | 1.4185 | 0.0959 |
| Playbook-Held-Out Split (Unseen Threat Profiles) | 5,823 | 831 | 1,664 | 15.99 | 27.88 | 34.13 | 4.0569 | 0.0849 |
| Sequence-Held-Out Split (Strictly Prefix-Disjoint) | 6,677 | 422 | 1,219 | 23.79 | 54.31 | 66.69 | 2.7623 | 0.2045 |
<!-- END GENERATED: benchmarks -->

<!-- BEGIN GENERATED: datasets -->
| Dataset | Samples | Provenance | Role |
|---|---|---|---|
| CHANAKYA-SYN | 8,318 | CONTROLLED_SIMULATION | Controlled ablation benchmark. Not real-world evidence. |
| CHANAKYA-ATT&CK | 4,171 | CONTROLLED_SIMULATION | Sequences built from real, cited ATT&CK `uses` edges; the ordering is analyst-constructed, so it is not an observed intrusion timeline. |
| CHANAKYA-DCF-SIM | 9,883 | CONTROLLED_SIMULATION | Defense-conditioned mappings. No qualifying REAL_OBSERVED record: no public source links a timestamped defender action to later attacker behaviour. |
<!-- END GENERATED: datasets -->

<!-- BEGIN GENERATED: research -->
| Model | Family | Top-1 % | Top-3 % | Top-5 % | NLL | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Markov (n-gram + backoff) | sequential, statistical | 30.43 | 48.26 | 50.87 | 3.8573 | 0.9021 | 0.1285 |
| GRU | sequential, neural | 29.57 | 53.91 | 68.70 | 2.7632 | 0.8503 | 0.1111 |
| CHANAKYA (ATT&CK-evidence BiLSTM, defense_id=0) | specialist | 24.35 | 53.48 | 68.70 | 2.8016 | 0.8333 | 0.0894 |
| TIE-style (non-sequential experts) | non-sequential, learned | 24.35 | 44.35 | 51.30 | 3.7983 | 0.9184 | 0.1255 |
| Most-Frequent | non-sequential, non-learned | 3.04 | 6.09 | 10.43 | 4.8365 | 0.9903 | 0.0024 |

Temporal split: train ≤ 2023 (3,111 samples), validation ≤ 2025 (830), test (230). Actor overlap train/test: 0.
<!-- END GENERATED: research -->

<!-- BEGIN GENERATED: uncertainty -->
| Target coverage | Empirical | Gap | Mean set size | Median |
|---|---|---|---|---|
| 0.99 | 0.9913 | +0.0013 | 140.3 | 141 |
| 0.95 | 0.9435 | -0.0065 | 44.8 | 45 |
| 0.90 | 0.9087 | +0.0087 | 25.0 | 22 |
| 0.80 | 0.8348 | +0.0348 | 13.6 | 10 |

Calibrated on 830 validation (2024-2025) records, evaluated on 230 untouched test (2026) records. AURC 0.6831; at 90% coverage the selective risk is 0.7368.
<!-- END GENERATED: uncertainty -->

<!-- BEGIN GENERATED: limitations -->
| Target coverage | Empirical | Gap | Mean set size | Median |
|---|---|---|---|---|
| 0.99 | 0.9913 | +0.0013 | 140.3 | 141 |
| 0.95 | 0.9435 | -0.0065 | 44.8 | 45 |
| 0.90 | 0.9087 | +0.0087 | 25.0 | 22 |
| 0.80 | 0.8348 | +0.0348 | 13.6 | 10 |

Calibrated on 830 validation (2024-2025) records, evaluated on 230 untouched test (2026) records. AURC 0.6831; at 90% coverage the selective risk is 0.7368.
<!-- END GENERATED: limitations -->
