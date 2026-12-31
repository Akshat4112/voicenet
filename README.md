# VoiceNet

**Local WAV feature extraction, CPU-only development path.** This checkout
supports a small, tested MFCC feature API on CPython 3.12 Linux x86_64.
Historical voice-attribute experiments, training scripts, notebooks and data
downloaders are retained as archival source; they are not supported or
installed by the current development package. No speaker-identification or
gender-inference efficacy is claimed.

## Verify the supported feature path

Start with the exact [CPU environment and installation guide](docs/CPU_FEATURES.md).
The source-only wheel installs only `voicenet` and
`voicenet.feature_extraction`. Do not use the historical requirement pins,
editable installs, unknown serialized models or the historical dataset
download scripts.

After installing the supported non-editable package into the prescribed
isolated environment, the feature API can be demonstrated without any
recorded speech:

```python
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from scipy.io.wavfile import write
from voicenet.feature_extraction import MFCC

with TemporaryDirectory() as work:
    # Invented non-speech samples, not a person's voice.
    samples = np.random.default_rng(42).integers(
        -1000, 1001, size=4000, dtype=np.int16)
    path = Path(work) / "fixture.wav"
    write(path, 16000, samples)
    features = MFCC(path)
    print(features.shape)  # frame count, 39 numeric features
```

The supported input is a trusted local mono integer PCM or normalized finite
floating WAV, at 8 or 16 kHz, at least one 25 ms frame. The existing
13-coefficient MFCC plus first/second deltas are preserved for that subset.
There is no resampling, upload, download, model loading or classification.
The regression tests use invented non-speech samples only; no benchmark
quality or accuracy result is implied.

## Historical research

The 2020 setup and requirements remain byte-identical under
[`legacy/`](legacy/README.md) for historical reference, and all prior
source/model/notebook/history references remain unchanged. The old model
pipeline deserializes unreviewed pickle files; do not execute it. The
historical source and research artifacts need separate safety, rights,
privacy, and reproducibility review before any inference or redistribution.
Nothing new has been released.

The existing [LICENSE](LICENSE) is retained unchanged; it does not establish
third-party data or model rights.
