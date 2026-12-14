# Third-party notices

## PatchTST

This distribution vendors the supervised PatchTST model and layers directly
from [yuqinie98/PatchTST at 204c21e](https://github.com/yuqinie98/PatchTST/tree/204c21efe0b39603ad6e2ca640ef5896646ab1a9/PatchTST_supervised).
PatchTST is described in *A Time Series Is Worth 64 Words: Long-term
Forecasting with Transformers* by Nie, Nguyen, Sinthong and Kalagnanam.
The upstream [Apache-2.0 license](third_party/PatchTST/LICENSE) is preserved.
The [source manifest](third_party/PatchTST/PROVENANCE.json) records package
paths and hashes.

Two vendored files have prominent modification notices. We made upstream
imports package-relative and limited the packaged backbone to the
upstream `revin=False` path so it can omit the unused RevIN source.
The independent [ARefN adapter](arefn_patchtst/adapter.py) translates the
configuration and passes the [batch, time, channel] history to the official
forecast method. The pinned PatchTST tree contained no applicable NOTICE
for these three files. Other forecasting baselines, datasets, checkpoints,
and historical validation receipts are provided separately where authorized.
