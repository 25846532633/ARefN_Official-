# Environment and portability

| Component | Requirements and validation |
| --- | --- |
| Runtime | Linux with POSIX file locks, Python 3.9.23 tested. PyTorch 2.8.0+cu128 and NumPy 1.24.4 were present during acceptance. The synthetic comparison used CPU and RTX A6000 with the same installed PyTorch. A matching CPU build or a supported CUDA build may be installed for the target host. |
| Editable installation | `pyproject.toml` uses setuptools >=64 and wheel. Keep the full bound checkout, including its public source bindings and configs. Editable install was evaluated with locally available setuptools 80.9.0 and wheel 0.45.1. |
| Mechanisms and statistics | Use Python standard library, NumPy and PyTorch from the same environment. Frozen replay still needs exact external artifacts. |
| Offline paper analysis | The separate paper-evidence package documents its optional dependencies. |
| Third-party predictors | External to this repository; consult the paper Supplement. |

Run `pip install -e .` from the checkout, then run the installed commands
from a neutral working directory. The application resolves source bindings,
configs and Legacy descriptors from the release root. Data, outputs and
external weights are command arguments. A full clean environment installation
with new dependency downloads remains unverified.

The internal regression comparing two code trees takes the original path as
an explicit argument. It is an audit tool and is outside the runtime
installation contract. The installed console scripts and isolated bootstrap
checks require no import from the original project during normal usage.
