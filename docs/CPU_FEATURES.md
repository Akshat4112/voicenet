# Supported CPU MFCC development environment

The supported install contract is intentionally feature-only: the same
historical `voicenet.feature_extraction.MFCC` operation, not inference on
speakers or gender, and not full legacy research reproduction. It uses
CPython 3.12 on Linux x86_64 with CPU wheels and no GPU requirement. This is
a development build, version `0.1.1.dev0`, not a release or publication.

## Exact artifact and dependency selection

The canonical lock contains hashes from the exact published PyPI artifact
metadata (checked 2026-12-31). The three compiled wheels are CPython 3.12
manylinux x86_64; the pure Python wheels are universal. Existing MFCC
operations use NumPy, SciPy, scikit-learn (scale), and Python Speech Features.
The latter is still the old 0.6 source-only distribution; it has no PyPI
provenance attestation, so its exact SHA-256 is required and build tooling is
hash-locked. No new vendored source or model/data artifact is committed.

| Artifact | Exact PyPI source |
| --- | --- |
| NumPy 2.6.0 | [Release](https://pypi.org/project/numpy/2.6.0/#files) |
| SciPy 1.18.1 | [Release](https://pypi.org/project/scipy/1.18.1/#files) |
| scikit-learn 1.10.0 | [Release](https://pypi.org/project/scikit-learn/1.10.0/#files) |
| python-speech-features 0.6 | [Source distribution](https://pypi.org/project/python-speech-features/0.6/#files) |
| joblib 1.6.0 | [Release](https://pypi.org/project/joblib/1.6.0/#files) |
| threadpoolctl 3.8.0 | [Release](https://pypi.org/project/threadpoolctl/3.8.0/#files) |
| narwhals 2.31.0 | [Release](https://pypi.org/project/narwhals/2.31.0/#files) |
| cloudpickle 3.1.3 | [Release](https://pypi.org/project/cloudpickle/3.1.3/#files) |

The final four packages are transitive dependencies of scikit-learn and
joblib, not separate feature or serialization APIs. The builder lock pins
[setuptools 84.2.1](https://pypi.org/pypi/setuptools/84.2.1/json),
[wheel 0.48.0](https://pypi.org/pypi/wheel/0.48.0/json) and
[packaging 26.4](https://pypi.org/pypi/packaging/26.4/json).
These are already verified builder versions in a separate project;
they are not declared as VoiceNet runtime dependencies. Dependency hashes
improve byte-level selection but do not constitute a complete upstream
security, provenance, or licensing review.

## Build and smoke-test

From an authorized source checkout, use package-index access only to install
the exact locked dependencies. The build and local package install then use
no package index. Do not execute legacy setup metadata, install editable
locations or load archived pickle/model/data artifacts.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --require-hashes --force-reinstall -r requirements-build.txt
.venv/bin/python -m pip install --only-binary=numpy,scipy,scikit-learn,joblib,threadpoolctl,narwhals,cloudpickle --no-binary=python-speech-features --no-build-isolation --require-hashes -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m pip wheel --no-build-isolation --no-index --no-deps -w wheelhouse .
.venv/bin/python -m pip install --no-index --no-deps wheelhouse/voicenet-0.1.1.dev0-py3-none-any.whl
.venv/bin/python -m pip check
.venv/bin/python -I -B scripts/verify_feature_package.py wheelhouse/voicenet-0.1.1.dev0-py3-none-any.whl
.venv/bin/python -I -B -m unittest discover -s tests -p test_mfcc.py -v
```

The hosted smoke uses the same interpreter family and commands in a clean
environment, non-cone source-only sparse checkout, exact pinned actions,
read-only token and no retained checkout credential. It refuses to run if
legacy data/model/notebook paths are present, checks archived install
metadata by original Git blob identity, verifies runtime distribution
versions and wheel contents, and exercises the installed MFCC API outside
the checkout. No data downloads, weight loading, upload, release, or training.

The tests cover invented non-speech mono input at 8/16 kHz, numerical and
shape agreement with the retained original feature operations, silence, a
single frame, normalized float input and refusal of malformed/unsupported
signals. This demonstrates engineering compatibility only, not the
quality of speaker classification, biometric representation, or scientific
performance.

## Legacy dependency PR disposition

All eight historical dependency PRs modify exactly one pin in the same old
requirements.txt. Individually merging any would retain the unsupported
legacy dependency stack, unknown model compatibility and executable
pickle-loading/data extraction paths. The current supported feature package
instead changes the active requirements and keeps the original files
byte-identical as explicit archives.

| PR | Historical proposed bump | Supported feature-path disposition |
| --- | --- | --- |
| #1 | Jinja2 2.11.3 | Removed from active runtime |
| #2 | Pygments 2.7.4 | Removed from active runtime |
| #3 | urllib3 1.26.5 | Removed from active runtime |
| #4 | Babel 2.9.1 | Removed from active runtime |
| #5 | IPython 7.16.3 | Removed from active runtime |
| #6 | NumPy 1.22.0 | Replaced by exact 2.6.0 CPU lock |
| #7 | joblib 1.2.0 | Replaced by exact 1.6.0 transitive CPU lock |
| #8 | certifi 2022.12.7 | Removed from active runtime |

Retire these old PRs only after the new exact package and hosted tests pass;
they are superseded in the **supported feature install**, not fixes to the
archived scripts. Abandoned legacy pins and historical release references
remain, and vulnerability/rights concerns for those unsupported assets
are not resolved by this change. Unknown .gmm serialized weights, notebooks,
data archives and real recordings are not read or loaded; the old
`pickle.load` prediction and downloader archive-extraction code are excluded
from the built wheel. Original source, Git history and license remain
unchanged. No release or distribution of research artifacts is authorized.
