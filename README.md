# CHANAKYA: AI-Based Cyber-Adversary Forecasting System

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MITRE ATT&CK aligned](https://img.shields.io/badge/MITRE-ATT%26CK%20aligned-orange.svg)](https://attack.mitre.org/)
[![MITRE D3FEND](https://img.shields.io/badge/MITRE-D3FEND-yellow.svg)](https://d3fend.mitre.org/)

> **BTech CSE Major Project**  
> **CHANAKYA** is an intelligent, defensive cyber-adversary forecasting system that understands security incidents in natural language, tracks incident state across conversations, maps observed behaviors to valid MITRE ATT&CK techniques, and forecasts multiple plausible next attacker techniques using a dedicated specialist ML sequence model.

---

## Architecture

CHANAKYA strictly decouples **numerical probabilistic forecasting** from **natural language understanding and reasoning**:

```
                         ANALYST (Terminal CLI)
                                 │
                   Natural Language or Slash Commands
                                 │
                                 ▼
                     CHANAKYA AGENT ORCHESTRATOR
                                 │
         ┌───────────────────────┼───────────────────────┐
         ▼                       ▼                       ▼
  ATT&CK VALIDATOR        INCIDENT STATE        LOCAL LLM (Ollama)
  • Constrained parsing   • Timeline tracking   • Grounded reasoning
  • Catalog lookups       • Observed techniques • Conversational chat
  • 175 Enterprise techs  • Active defenses     • Zero number hallucination
         │                       │
         └───────────┬───────────┘
                     │
                     ▼
       SPECIALIST FORECASTING ENGINE
       • CHANAKYA-DCF Model (Bidirectional LSTM)
        • Top-1: 46.9% | Top-3: 85.7% | Top-5: 93.5%  (in-distribution random split; see limitations)
       • Post-hoc Temperature Scaled Calibration (ECE: 0.0959, T* = 1.0445)
       • N-gram Historical Support & OOD Detection
                     │
                     ▼
       COUNTERFACTUAL SIMULATION ENGINE
       • Neural Defense Conditioning: P(next | state, defense)
       • Mathematical Defense Response Fingerprint (DRF)
       • Total Variation Distance & Jensen-Shannon Divergence
       • Multi-Dimensional Perturbation Stability Benchmark
```

### Core Architectural Principles
1. **Auditable ML vs. LLM Separation:** The LLM *never* invents numerical probabilities or ATT&CK IDs. Probabilities originate strictly from the trained PyTorch sequence model; ATT&CK technique IDs must pass catalog validation.
2. **Pure Neural Defense Conditioning:** The PyTorch model conditions directly on defense embeddings ($P(\text{next} \mid \text{state}, \text{defense})$ vs $P(\text{next} \mid \text{state}, 0)$), avoiding heuristic probability perturbations.
3. **Mathematically Conserved Defense Response Fingerprint (DRF):** Evaluated across all 175 techniques, ensuring probability conservation ($\sum \Delta P \equiv 0$, Suppressed Mass $\equiv$ Redistributed Mass).
4. **Three Genuinely Separate Models (Zero Leakage):** Evaluated using three dedicated models trained from scratch on their respective training partitions (Random Split, Playbook-Held-Out Split, Sequence-Held-Out Split).
5. **Analyst-in-the-Loop Decision Support:** CHANAKYA is strictly defensive decision support. It does not perform autonomous exploitation or automated system changes.

---

## Experimental Benchmark Results

*Authoritative source: `experiments/experiment_manifest.json` (Dataset SHA-256: `4bd653258ecfbf69`)*  
*Scientific framing: Synthetic ATT&CK-aligned sequence benchmark with real CTI provenance references.*

| Evaluation Split Scheme | Test Samples | Top-1 Accuracy | Top-3 Accuracy | Top-5 Accuracy | Cross-Entropy Loss | Calibrated ECE |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Split (80/10/10)** | 833 | **46.94%** | **85.71%** | **93.52%** | **1.4185** | **0.0959** |
| **Root-Family / Prefix-Disjoint (Unseen Root Families)** | 1219 | **23.79%** | **54.31%** | **66.69%** | **2.7623** | **0.2045** |
| **Playbook-Held-Out (Unseen Threat Profiles)** | 1664 | **15.99%** | **27.88%** | **34.13%** | **4.0569** | **0.0849** |

## Public CyOTE Incident-Reconstruction Evaluation

`data/cyote_insights_eval.json` is a separate, opt-in evaluation corpus converted
from the public Idaho National Laboratory CyOTE Insights source
([idaholab/Insights](https://github.com/idaholab/Insights)). It uses only the
published `report_techniques.json` and `report_techniques_timing.json` records,
ordered by CyOTE's `TimingOrder`, and filters unsupported names to the current
175-technique vocabulary.

This corpus is **not** raw telemetry and is not mixed into CHANAKYA training by
default. Its provenance class is `PUBLIC_INCIDENT_RECONSTRUCTION`, not
`REAL_OBSERVED`. Source commit, URLs, license, incident IDs, mapped IDs, and
ordering evidence are retained in the converted artifact. The CyOTE sources and
the converted corpus do not establish sentence-level or timestamp-verifiable
enterprise incident ground truth.

### Post-Hoc Probability Calibration
- Learned Optimal Temperature: $T^* = 1.0445$ (L-BFGS optimization on validation set)
- Validation Expected Calibration Error (ECE): 0.0827 $\to$ **0.0678** (18.06% error reduction)
- Multi-Class Brier Score: 0.6507 $\to$ **0.6477**

---

## CLI Interface & Commands

CHANAKYA provides a rich conversational terminal interface:

```bash
python main.py
```

### Command Reference
| Command | Arguments | Description |
| :--- | :--- | :--- |
| `/status` | *(none)* | View current incident ID, attack stage, observed techniques, and active defenses |
| `/forecast` | `[top_k=5]` | Run specialist sequence model to forecast next attacker techniques |
| `/counterfactual` | `<defense_id\|name>` | Simulate defensive intervention & compute Defense Response Fingerprint |
| `/defenses` | *(none)* | Browse available D3FEND-aligned defensive interventions |
| `/timeline` | *(none)* | Display chronological attack observation timeline |
| `/stability` | *(none)* | Run multi-dimensional perturbation benchmark (Ablation, Reorder, Noise, Substitution) |
| `/brief` | *(none)* | Generate an executive security incident brief |
| `/lookup` | `<technique_id>` | Look up detailed MITRE ATT&CK technique knowledge (e.g. `/lookup T1078`) |
| `/reset` | *(none)* | Clear current incident state and start a new investigation |
| `/export` | `[filename]` | Export current incident state, observations, and forecasts to JSON |
| `/mode` | `analyst\|research` | Switch between concise analyst output and complete research/debug output |
| `/help` | *(none)* | Display command reference manual |
| `/exit` | *(none)* | Exit the CHANAKYA session |

---

## Example Analyst Conversation

```text
[USER] > The attacker compromised an employee account and started enumerating domain users.

CHANAKYA:
I identified the following ATT&CK-aligned behaviors:
  • T1078 — Valid Accounts [✔]
  • T1087 — Account Discovery [✔]

Current attacker state:
  Initial Access → Discovery

Forecast (Next Likely Attacker Techniques):
  • T1560    Archive Collected Data        86%  [Collection]
  • T1052    Exfiltration Over Physical     5%  [Exfiltration]
  • T1567    Exfiltration Over Web Service  4%  [Exfiltration]
  • T1570    Lateral Tool Transfer          1%  [Lateral Movement]
  • T1485    Data Destruction               1%  [Impact]
Confidence: HIGH | Historical Support: MODERATE

Why:
After observing [T1078, T1087], the adversary is positioned in the Discovery phase.
The model ranks T1560 highest (86%) because attackers typically stage and compress data
prior to exfiltration.

[USER] > What happens if we isolate the compromised host?

CHANAKYA:
Simulated Defensive Intervention: Isolate Affected Host [isolate_host]
D3FEND Reference: D3-NI (Network Isolation)
Directly Mitigates: T1021, T1071, T1041, T1567

Defense Response Fingerprint (DRF) — 175-Technique Distributional Shift:
  • Total Suppressed Mass:   6.03%
  • Redistributed Mass:      +6.03%
  • Net Probability Shift:   +0.0000% (Conserved: ∑ ΔP ≡ 0)
  • Total Variation Dist:    0.0603
  • Jensen-Shannon Div:      0.0028
  • Mitigation Efficiency:   0.0%

Top Probability Shifts:
  • T1567    Exfiltration Web Service    4% →  1% (-3.0%) [Suppressed]
  • T1052    Exfiltration Over Physical  5% →  8% (+3.0%) [Displaced]

Operational Side Effects to Consider:
  ⚠ Disconnects host from management console and legitimate network services

[USER] > What have we established about this incident so far?

CHANAKYA:
Here is what we have established about this incident so far:
• Incident ID: INC-2026-001 (Active)
• Current Stage: Initial Access → Discovery
• Confirmed Behaviors:
  - T1078: Valid Accounts
  - T1087: Account Discovery
• Simulated Defenses: Isolate Affected Host (Network Isolation)
• Top Predicted Follow-Up: T1560 (Archive Collected Data) at 86% likelihood
```

---

## Installation & Setup

### 1. Prerequisites
- Python 3.11+
- Git
- (Optional) [Ollama](https://ollama.ai) for local LLM conversational reasoning (`qwen3:8b`)

### 2. Local Installation
```bash
# Clone the repository
git clone https://github.com/your-repo/MAJPROJ.git
cd MAJPROJ

# Create and activate virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Model Checkpoint & Training
A pre-trained, calibrated model checkpoint is provided in `models/chanakya_dcf.pt`.
To retrain and run the 3-split benchmark suite:
```bash
python -m src.forecasting.train --epochs 15 --batch-size 64
```
*Outputs an updated model checkpoint and writes `experiments/experiment_manifest.json`.*

### 4. Running the Smoke Test
Verify all 6 sub-systems end-to-end:
```bash
python smoke_test.py
```

### 5. Running Full Unit Test Suite
Execute the pytest suite:
```bash
python -m pytest tests -v
```

### 6. Launch the Interactive CLI
```bash
python main.py
```

---

## Ollama Local LLM Integration

CHANAKYA functions in **standalone mode** (using deterministic grounded reasoning) out of the box. To connect a local LLM for full multi-turn conversational dialogue:

1. Install Ollama from [ollama.ai](https://ollama.ai)
2. Pull the model:
   ```bash
   ollama pull qwen3:8b
   ```
3. Start the Ollama server:
   ```bash
   ollama serve
   ```
4. CHANAKYA will automatically detect Ollama at `http://localhost:11434`.

---

## Docker Deployment

### Run Standalone via Docker
```bash
# Build the container (loads pre-trained checkpoint without retraining)
docker build -t chanakya:latest .

# Run interactive session
docker run -it --rm chanakya:latest
```

### Run with Ollama via Docker Compose (with NVIDIA GPU support)
```bash
docker compose up -d
docker attach chanakya-cli
```

---

## Scientific Scope & Limitations

1. **No Real-Observed Evidence (Primary Limitation):** All three registered datasets are `CONTROLLED_SIMULATION` — see the generated dataset table above for per-dataset provenance. `CHANAKYA-SYN` uses hand-authored playbook templates with advisory references attached as provenance metadata. `CHANAKYA-ATT&CK` draws technique membership from real cited ATT&CK `uses` edges but orders each window by kill-chain phase, because ATT&CK records no event chronology, so it is not an observed intrusion timeline. `CHANAKYA-DCF-SIM` is fully simulated: no public source links a timestamped defender action to a later attacker behaviour. Reported accuracies measure controlled-simulation performance and must not be cited as real-world forecasting accuracy.
2. **Distribution Shift Degrades Sharply:** In-distribution Top-1 is 46.94%, but falls to 23.79% on prefix-disjoint splits and 15.99% on unseen threat profiles. The model does not currently generalize across adversary profiles.
3. **Defensive Decision Support Only:** CHANAKYA provides probabilistic risk distributions to assist security analysts. It does not replace analyst judgment.
4. **Probability Conservation:** Counterfactual analysis computes full 175-element shifts where probability mass is strictly conserved ($\sum \Delta P \equiv 0$).
5. **Sensitive To Short Prefixes:** The stability analyzer rates short prefixes such as `T1078 -> T1087` unstable, with ~87% maximum per-technique probability change under single-observation ablation. Prefer the calibrated uncertainty sets over any single ranked technique.
6. **No Guaranteed Predictions:** Real-world adversaries may exhibit novel zero-day techniques outside known taxonomy.
7. **No Production Validation:** The system has not been validated against operational incident data or analyst ground truth. It is an academic prototype.
8. **MITRE Catalog Scope:** Covers 175 enterprise techniques and 12 D3FEND-aligned defensive mitigations.

### Reporting terminology

- **Intervention Sensitivity** is the fraction of suppressed forecast probability mass assigned to techniques catalogued as mitigated by the simulated defense. It is a distribution-shift measure, never empirical defense effectiveness.
- **Retained candidate mass** is the raw probability mass kept by beam search. **Conditional path probability within the retained beam** is renormalized over only those retained paths. Modeled paths are future hypotheses, not observed attack sequences.
- A multi-defense request produces **separate marginal simulations against one common baseline**. The model has no joint-defense condition and does not produce a combined-intervention forecast.
- **Forecast eligibility** asks whether validated sequence evidence exists to run the model. **Forecast reliability** reports model confidence and historical/OOD support; an eligible OOD sequence can still have low reliability.

<!-- BEGIN GENERATED: benchmarks -->
| Split | Train | Val | Test | Top-1 % | Top-3 % | Top-5 % | CE loss | ECE |
|---|---|---|---|---|---|---|---|---|
| Random Split (80/10/10) | 6,654 | 831 | 833 | 46.94 | 85.71 | 93.52 | 1.4185 | 0.0959 |
| Playbook-Held-Out Split (Unseen Threat Profiles) | 5,823 | 831 | 1,664 | 15.99 | 27.88 | 34.13 | 4.0569 | 0.0849 |
| Sequence-Held-Out Split (Strictly Prefix-Disjoint) | 6,677 | 422 | 1,219 | 23.79 | 54.31 | 66.69 | 2.7623 | 0.2045 |
<!-- END GENERATED: benchmarks -->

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
