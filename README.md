# ARefN

Adaptive Reference Normalization learns a normalization center by weighting
historical references and forecasting with a shared PatchTST backbone. The
main branch uses historical scale normalization and a jointly trained
residual branch. This candidate uses the official supervised PatchTST
implementation from a fixed revision, with its internal RevIN disabled
through the upstream configuration.

## Installation and inspection

Use Python 3.9 or later on Linux. Install the PyTorch build appropriate to
your CPU or CUDA runtime, then install from this source checkout.

```sh
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -B -m arefn.runner inspect --dataset Exchange
python -B -m arefn.experiments.run list
```

See [DATASETS.md](DATASETS.md) for the external data format and acquisition
instructions, and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for running a new
experiment and interpreting its identity.

## Relation to the paper

The archived paper results were produced by a historical backbone with the
same configured forecast operations and parameter layout. This candidate
uses an independent source binding and the official backbone. Synthetic
equivalence checks cover the tested forecasts and training behavior.
New runs have their own source identity and checkpoints. Historical metrics,
weights and restricted evidence are supplied through the paper's Data
Availability process.

The ARefN project license and PatchTST attribution are in
[LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
