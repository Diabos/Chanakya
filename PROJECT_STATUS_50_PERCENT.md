# CHANAKYA - 50 Percent Milestone

This folder is a separate submission snapshot for the first 50 percent of the
project. It is not the complete research-development version.

## Included

- Interactive terminal CLI
- ATT&CK and D3FEND catalogs
- Natural-language incident parsing
- Incident state and timeline tracking
- Specialist PyTorch next-technique forecasting
- Counterfactual defense simulation
- Ollama integration
- Core smoke test
- Core unit tests
- Docker and Docker Compose configuration
- Pretrained model checkpoints
- Synthetic, CTI, and CyOTE evaluation data

## Intended Demonstration Scope

Present the following as a working 50 percent prototype:

1. Enter an incident description in natural language.
2. Validate extracted ATT&CK techniques.
3. Run a forecast.
4. Simulate a defensive intervention.
5. Review incident status and timeline.
6. Generate an executive brief.
7. Run the smoke test.

## Excluded from This Milestone Snapshot

- Advanced experiment orchestration
- Architecture-comparison research suite
- Generated publication artifacts
- Scratch experiment outputs

The main project folder remains the source for the complete implementation.

## Validation

Run:

```powershell
python smoke_test.py
python -m pytest tests -q
```
