# Reproducibility

Every number in `README.md`, `MODEL_CARD.md` and `RESULTS.md` is generated from a
single artifact:

| Artifact | Role |
|---|---|
| `experiments/experiment_manifest.json` | **single source of truth**: controlled-ablation benchmarks *and* the research results (synced in by the suite) |

Nothing in the documentation is hand-typed. `experiments/docgen.py` rewrites every
generated block from the manifest, so documentation cannot drift from the run that
produced it. `experiments/research_results.json` is retained as the raw output of
the research suite; `docgen` only reads it to warn if it has drifted from the
manifest.

## Environment

| Component | Version |
|---|---|
| Python | 3.11.9 |
| PyTorch | 2.13.0+cpu |
| Platform used for recorded runs | Windows 10 (10.0.26200) |

```bash
pip install -r requirements.txt
```

All experiments set an explicit seed (default 42). CPU and GPU runs will not
produce bit-identical numbers; the recorded figures come from CPU runs.

## Data provenance

| Dataset | Provenance class | SHA-256 (first 16) |
|---|---|---|
| CHANAKYA-SYN (`data/chanakya_dcf_8318.json`) | `CONTROLLED_SIMULATION` | `4bd653258ecfbf69` |
| CHANAKYA-ATT&CK (`data/chanakya_cti.json`) | `CONTROLLED_SIMULATION` | `fb976a96346a80d7` |
| CHANAKYA-DCF-SIM (`data/chanakya_dcf_sim.json`) | `CONTROLLED_SIMULATION` | `083369aee732ad19` |
| Defense mapping (`data/dcf_real_defense_mapping.json`) | `CONTROLLED_SIMULATION` | `217741888e56337d` |
| CyOTE public reconstruction evaluation (`data/cyote_insights_eval.json`) | `PUBLIC_INCIDENT_RECONSTRUCTION` | build artifact; hash varies only with source conversion |

These digests describe the committed artifacts. Regenerating a corpus changes its
hash without changing its provenance class, so re-verify with
`Get-FileHash <path> -Algorithm SHA256` (or `sha256sum`) after any rebuild rather
than trusting this table.

The four classes are not interchangeable:

- `REAL_OBSERVED` — an external artifact records the event.
- `CONTROLLED_SIMULATION` — derived from real entities or edges, but the sequence,
  intervention or outcome was constructed by the experimenter.
- `SYNTHETIC_COUNTERFACTUAL` — a hypothetical used for counterfactual analysis;
  never evidence.
- `PUBLIC_INCIDENT_RECONSTRUCTION` — a public case-study reconstruction, not
  raw telemetry or a claim of `REAL_OBSERVED` status.

**No dataset in this repository is classified `REAL_OBSERVED`.** `CHANAKYA-ATT&CK` is
the important case: each record's *membership* is backed by real, cited ATT&CK
`uses` edges, but the *ordering* of techniques within a window is constructed by
sorting on kill-chain phase. A record therefore carries both facts explicitly:

```json
{
  "provenance_class": "CONTROLLED_SIMULATION",
  "membership_provenance": "REAL_OBSERVED",
  "ordering_provenance": "ANALYST_CONSTRUCTED"
}
```

Reading these sequences as observed intrusion timelines would be an overclaim, so
`src/cti/extract.py` refuses to label them `REAL_OBSERVED`. The temporal results in
`RESULTS.md` measure forecasting of *constructed* sequences, which is a weaker
claim than real-world adversary forecasting and is worded that way throughout.

`src/data/provenance.py` enforces the classes at construction time, and
`src/data/registry.py` records each dataset's role.

**ATT&CK source.** The real corpora are built from the MITRE ATT&CK STIX bundle:

```
https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json
```

Cached at `data/raw/enterprise-attack.json` (~53.8 MB). Building the corpora:

```bash
python experiments/run_all.py --stage datasets
```

The bundle is versioned upstream, so a rebuild against a newer release will change
corpus sizes. Pin the bundle when reproducing a specific run. The committed raw
bundle SHA-256 is `dc1639caa5501d720e280cf1cbd8fbe009884a0c9b3e6e9ed9d0c25166c3d8f4`;
it is recorded separately from the frozen forecast vocabulary below.

**CyOTE public reconstruction evaluation.** The pinned source commit is
`e248367ea049c4221c73f57dfa18d08225ea1f03` in
`https://github.com/idaholab/Insights`. Raw downloaded files are under
`data/raw/cyote_insights/`:

- `report_techniques.json` — SHA-256 `5b28b8aa32d027f4860326168140720f5031c3e49392c2f1bc3bb2593a235be3`
- `report_techniques_timing.json` — SHA-256 `004cc19a23a3e5e02f15a3bd95ea54f41d603b3e15034694b9e1b91e4191d6d9`
- `LICENSE` — MIT; SHA-256 `a77b27fa83e959cc5594bfedac06df07ddccce6cbd377c3fd5403bdca05a1b94`

Build or rebuild only the separate evaluation artifact:

```bash
python -m src.cti.cyote
python experiments/run_all.py --stage cyote
```

The artifact is `data/cyote_insights_eval.json`. It is
`PUBLIC_INCIDENT_RECONSTRUCTION`, not raw telemetry or `REAL_OBSERVED`, and is
never added to the synthetic training path. Conversion preserves source URLs,
license, commit, case-study IDs, TimingOrder evidence, and drops techniques
that cannot be mapped into the frozen vocabulary.

**Forecast vocabulary and knowledge source are intentionally separate.** CHANAKYA
uses a frozen vocabulary of 175 parent ATT&CK techniques for forecasting model
reproducibility. The bundled `data/raw/enterprise-attack.json` is a broader STIX
knowledge source retained for retrieval and metadata; it is not the forecasting
vocabulary. The catalog in `knowledge/attack_catalog.json` records the frozen
forecasting vocabulary release, while the raw bundle should be pinned by its
release and SHA-256 when rebuilding it.

## Reproducing the full study

```bash
python experiments/run_all.py            # every stage, in order
python experiments/run_all.py --strict   # non-zero exit on any failure
```

Individual stages:

```bash
python experiments/run_all.py --stage datasets
python experiments/run_all.py --stage temporal --retrain
python experiments/run_all.py --stage conformal
python experiments/run_all.py --stage paths
python experiments/run_all.py --stage faithful
python experiments/run_all.py --stage docs
```

Or the research suite directly:

```bash
python experiments/research_suite.py --stages temporal baselines --epochs 15 --retrain
```

The temporal checkpoint (`models/chanakya_cti_temporal.pt`) is reused unless
`--retrain` is passed, so repeat runs are fast and comparable.

## Stage contracts

| Stage | Reads | Writes | Deterministic given |
|---|---|---|---|
| `datasets` | `data/raw/enterprise-attack.json` | `data/chanakya_cti.json`, `data/chanakya_dcf_sim.json` | pinned STIX bundle |
| `cyote` | pinned CyOTE raw JSON + license | `data/cyote_insights_eval.json` | source commit and frozen vocabulary |
| `temporal` | CTI corpus | `models/chanakya_cti_temporal.pt`, results | seed, epochs |
| `conformal` | validation + test partitions | `models/conformal_calibration.json` | temporal checkpoint |
| `paths` | any usable checkpoint | results | checkpoint |
| `faithful` | any usable checkpoint | results | checkpoint |
| `docs` | manifest | `README.md`, `MODEL_CARD.md`, `RESULTS.md` | artifacts |

Re-running the pipeline is idempotent: a second run with the checkpoint in place
reports `Updated: no changes`.

Conformal calibration is persisted once and only ever read at inference time. If
`models/conformal_calibration.json` is absent, `quantify_forecast_uncertainty`
reports that no distribution-free guarantee is available instead of returning a
set that merely looks rigorous.

The suite also syncs its results into `experiment_manifest.json["research"]`. That
sync is deliberately skipped when `--output` points anywhere other than
`research_results.json`, so a scratch run cannot overwrite the published record.

## Verifying a checkpoint

```python
from src.data.registry import dataset_hash
from pathlib import Path
import torch

ckpt = torch.load("models/chanakya_cti_temporal.pt", map_location="cpu", weights_only=False)
print(ckpt["dataset_hash"], dataset_hash(Path("data/chanakya_cti.json")))
print(ckpt["optimal_temperature"], ckpt["split_name"])
```

## Tests

```bash
pytest -q
```

The suite covers the forecasting engine, counterfactual conservation, agent
routing, CLI, and the research extensions (provenance classes, citation parsing,
temporal splits, baselines, conformal guarantees, path search, faithfulness).

## Docker

The image is inference-only and never trains:

```bash
docker compose up                 # analyst interface + local LLM
docker compose run --rm trainer   # opt-in training, separate from `up`
```

`data/raw/` and `__pycache__` are excluded by `.dockerignore`; the corpora must be
built once on the host before deployment.