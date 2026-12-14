# Independent reproduction

The public candidate has three source bindings, for the core runner,
ablations, and independent evaluation. Its configurations retain the paper
task geometries and training recipes. Write each run to a new output directory
outside the source and data trees. Use datasets whose hashes match the
configs. The [data guide](DATASETS.md) describes the accepted inputs.

## Run a new experiment

Inspect the task before training. For Exchange the primary preset is L336
and H192. The old H720 comparison keeps its own ablation identity.

```sh
python -B -m arefn.runner inspect --dataset Exchange
python -B -m arefn.runner train --dataset Exchange --seed 42 --device cpu --data-root "$DATA_ROOT" --output-root "$OUT"
python -B -m arefn.experiments.run list
python -B -m arefn.experiments.run inspect --cell "$CELL_ID"
```

An ablation training invocation also requires `--confirm-train-validation`
and a fresh `--output` directory. Use `--help` on the relevant module for
the current interface. The held-out evaluation entry requires selected
checkpoint receipts from the same public binding. The default runner
requires the complete configured seed set and preserves its Test-once
ledger. Independent evaluation checks its own source binding, complete
Validation records, selected checkpoint hash and explicit authorization flag.

Authorized historical bare tensor state dictionaries can be checked for
structural compatibility, with strict name and shape matching. Historical
run receipts remain under the historical source binding. Results from a
new run retain the new binding even when model tensor layouts coincide.
A training trajectory or a reported endpoint requires experimental
verification beyond the supplied synthetic comparisons.

## Review evidence and synthetic checks

The authors provide a separate offline paper-evidence package. It checks
the registered manuscript and Supplement against archived numbers without
opening training or Test datasets. Historical mechanism replay and paired
statistics can require separately authorized cache or loss files with
the recorded hashes. The source-only distribution can be unpacked and
inspected without private receipts.

The [equivalence summary](verification/EQUIVALENCE_SUMMARY.json) records the
tested CPU and GPU cases and backend limits. The regression worker in
`verification/equivalence_worker.py` takes an explicit source tree and
generates its inputs. Its synthetic checkpoint fixture and temporary
training snapshots are excluded from distribution.
