# ARefN dataset acquisition and identity

Keep dataset files in an external `DATA_ROOT`. The paths in `configs/` are
relative to that root, including the initial `datasets/` directory.
Always check the configured SHA256. Neither the review ZIP nor the local
release includes datasets. Public availability and redistribution permission
are recorded separately.

## Acquisition and placement

| Task | Source and verified input | Place under `DATA_ROOT` |
|---|---|---|
| ETTh1 | Official [ETT CSV at 1d16c8f](https://github.com/zhouhaoyi/ETDataset/blob/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv). CSV conversion matched the frozen binary. | `datasets/ETTh1/data.dat` |
| ETTm1 | Official [ETT CSV at 1d16c8f](https://github.com/zhouhaoyi/ETDataset/blob/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTm1.csv). CSV conversion matched the frozen binary. | `datasets/ETTm1/data.dat` |
| Exchange | [Timestamped CSV mirror](https://github.com/wayne155/multivariate_timeseries_datasets/blob/main/exchange_rate/exchange_rate.csv), raw SHA256 `48b4d9d3d508f5104162e85b9a6042e3557fde11aa9f2944eba8c0d0efc89842`. Conversion matched the frozen binary. The [LSTNet archive](https://github.com/laiguokun/multivariate-time-series-data/blob/7f402f185cc2435b5e66aed13a3b560ed142e023/exchange_rate/exchange_rate.txt.gz) has the same shape and different observations. | `datasets/ExchangeRate/data.dat` |
| Weather | [Autoformer benchmark collection](https://github.com/thuml/Autoformer) and [Jena station archive](https://www.bgc-jena.mpg.de/wetter/). Two extant benchmark CSVs converted to the frozen binary. The upstream archive revision for these bytes remains unverified. Use a matching CSV or matching BasicTS split arrays. | `datasets/Weather/data.dat` |
| AED | [Zenodo 4659727 v1](https://zenodo.org/records/4659727), `australian_electricity_demand_dataset.zip`. | `datasets/australian_electricity_demand_dataset/australian_electricity_demand_dataset.tsf` |
| KDD18 | [Zenodo 4656756 v4](https://zenodo.org/records/4656756), `kdd_cup_2018_dataset_without_missing_values.zip`. | `datasets/kdd_cup_2018_dataset_without_missing_values/kdd_cup_2018_dataset_without_missing_values.tsf` |
| Oikolab | [Zenodo 5184708 v1](https://zenodo.org/records/5184708), `oikolab_weather_dataset.zip`. | `datasets/oikolab_weather_dataset/oikolab_weather_dataset.tsf` |

The tested Legacy split assets use the [BasicTS preparation format](https://github.com/GestaltCogTeam/BasicTS/tree/af710259415757970cb43cbac6a31d4aad4b13ba/scripts/data_preparation).
The [dataset guide](https://github.com/GestaltCogTeam/BasicTS/blob/af710259415757970cb43cbac6a31d4aad4b13ba/docs/dataset_design.md)
describes the preprocessed archive. If obtaining a new archive, extract only
the four directories needed here. The converter checks the final frozen
hash even if the archive layout appears identical.

## Convert or place

Run from the release root using the interpreter where `requirements.txt`
is available. Each invocation writes into a fresh output dataset directory.
Example choices for the converter follow.

```bash
set -e
python -B -m arefn.dataset_tools convert-legacy --dataset ETTh1 --source-csv "$ETTH1_CSV" --data-root "$DATA_ROOT"
python -B -m arefn.dataset_tools convert-legacy --dataset Weather --split-dir "$BASICTS_ROOT/Weather" --data-root "$DATA_ROOT"
python -B -m arefn.dataset_tools place-tsf --dataset AED --archive "$AED_ZENODO_ZIP" --data-root "$DATA_ROOT"
python -B -m arefn.dataset_tools verify --dataset AED --data-root "$DATA_ROOT"
```

Use one of `--source-csv` and `--split-dir` for each Legacy task. A single
`date` column and the original ordered variables are required for CSV. Supply
`--encoding cp1252` if an otherwise verified benchmark CSV uses that
encoding. For Monash an already extracted TSF can be placed manually at the
exact path above and checked with `verify`. `place-tsf` compares the upstream
archive filename and published MD5 and the unpacked TSF SHA256 before writing.
The direct archive download was unavailable in this G3A environment. The
existing raw TSFs and their frozen identity hashes were checked locally.

### Data semantics

The Legacy binary is little-endian float32, contiguous C order
`[time, variable, plane]`. Plane 0 holds the observation. Planes 1–4 hold
tiled timestamp features in this order.

| Plane | Formula |
|---|---|
| 1 | Zero-based row index modulo steps per day, divided by steps per day |
| 2 | Weekday index with Monday zero, divided by 7 |
| 3 | Day of month minus 1, divided by 31 |
| 4 | Day of year minus 1, divided by 366 |

Steps per day are 24/96/1/144 for ETTh1/ETTm1/Exchange/Weather. ETT takes
the first 20 × 30 days of rows. CSV conversion preserves the source row
and channel order. The matching Weather CSVs contain one non-increasing
calendar step and no reorder is made. Exchange mirror dates are those of
the matched timestamped encoding. The timestamp-free LSTNet archive does
not establish those exact calendar dates. `desc.json` is emitted from the
verified project template. The formal ARefN loader consumes plane 0 only.
Train/Validation use the official config cutpoints, including 5313/6071
for Exchange and 36888/42157 for Weather. NPY source partitions provide row
ordering only.

For AED, KDD18, and Oikolab the frozen UTC-like naive timestamp grid uses
the common intersection and preserves TSF file row order. KDD18 corrects
60 hourly series starts at second 01 to second 00. Observation values are
retained. The official without-missing archive already supplies the
upstream missing-value treatment. Release parsing rejects missing values
inside the aligned prefix. Dynamic windows follow the exact stored cutpoints.
Validation history may include preceding Train observations. Its forecast
targets remain within Validation.

All tasks fit per-channel population mean and standard deviation on Train
only and map exact zero standard deviations to one. Legacy casts moments to
float32 before transforming. Monash computes the transform in float64 and
casts results to float32 once. `fingerprint` reports split and scaler
fingerprints; `--verify-archived-test-target-hash` explicitly performs a
data-only comparison to historical target identities after an existing
Validation freeze. It creates no Test loader, checkpoint receipt or metric.

## Reproduction scope

`BYTE_IDENTICAL` means the frozen artifact SHA256 matched. A source can be
`MODEL_INPUT_TARGET_IDENTICAL` if the entire observation plane, scaler,
origins and standardized targets agree while the full artifact differs.
`SHAPE_ONLY` and `UNVERIFIED` are weaker findings and confer no runtime
eligibility. The current runtime retains its exact artifact hash gate.

The acquisition table in the separate paper-evidence package
contains raw, preprocessed and archive evidence. Data provenance does not
establish the right to redistribute a given mirror or processed copy.

## Reviewed file identities

The exact official TSF payloads are pinned below. Check the record version,
ZIP filename and published archive MD5 with `arefn-data place-tsf`, and
verify already extracted files by their SHA256.

| Task | TSF SHA256 |
| --- | --- |
| AED | `73af0efd30a102d63b7e4ae2972ced64d4172eba20cfd4614016a8c83a748c7f` |
| KDD18 | `4485e9fae7371b6e1b4272460fdfe847c4807cb98464ee41fdd4571303c4b515` |
| Oikolab | `106716ac021d63c25d680781643c80b942ef94c5b21d3d93563f40855b6bfd88` |

Two previously available Weather CSV variants matched after conversion.
Their raw SHA256 values are
`3707118a7727b3f535389741654e246db643bf211c883b5a41bcc748b9fa2c73`
and `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`.
The expected converted payload SHA256 is
`47e909a5b898edaf46c0aeae36d30b1a7eb2eaf64b3973a78b29cb3911cd4c55`.
The links above are acquisition leads. The exact Weather archive revision
and permission to redistribute either mirrored file remain unresolved.
