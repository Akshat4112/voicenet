"""Verify the exact source-only installed feature wheel without external data."""
from email.parser import BytesParser
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import sys
import zipfile

from packaging.requirements import Requirement

EXPECTED = {
    "numpy": "2.6.0", "scipy": "1.18.1", "scikit-learn": "1.10.0",
    "python-speech-features": "0.6", "joblib": "1.6.0", "threadpoolctl": "3.8.0",
    "narwhals": "2.31.0", "cloudpickle": "3.1.3",
}
DIRECT = {"numpy", "scipy", "scikit-learn", "python-speech-features"}
RETIRED = ("certifi", "ipython", "babel", "urllib3", "pygments", "jinja2", "requests", "wget", "pandas", "sklearn")
PACKAGE_FILES = {"voicenet/__init__.py", "voicenet/feature_extraction/__init__.py",
                 "voicenet/feature_extraction/mfcc.py"}


def verify(wheel_path):
    assert sys.platform == "linux" and platform.machine() == "x86_64"
    assert platform.python_implementation() == "CPython" and sys.version_info[:2] == (3, 12)
    with zipfile.ZipFile(wheel_path) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)), "duplicate wheel members"
        meta = [name for name in names if name.endswith(".dist-info/METADATA")]
        assert len(meta) == 1
        dist_prefix = meta[0].removesuffix("METADATA")
        assert {name for name in names if not name.startswith(dist_prefix)} == PACKAGE_FILES
        assert dist_prefix + "licenses/LICENSE" in names, "existing license file not packaged"
        parsed = BytesParser().parsebytes(archive.read(meta[0]))
        assert parsed["Name"].lower() == "voicenet"
        assert parsed["Version"] == "0.1.1.dev0"
        requirements = [Requirement(r) for r in parsed.get_all("Requires-Dist", [])]
        assert {r.name.lower() for r in requirements} == DIRECT
        assert all(str(r.specifier) == "==" + EXPECTED[r.name.lower()] for r in requirements)

    # Use isolated Python and an external working directory, never source path shadowing.
    import voicenet
    from voicenet.feature_extraction import MFCC
    assert Path(voicenet.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    assert callable(MFCC)
    assert version("Voicenet") == "0.1.1.dev0"
    assert {name: version(name) for name in EXPECTED} == EXPECTED
    for name in RETIRED:
        try:
            version(name)
        except PackageNotFoundError:
            continue
        raise AssertionError(f"obsolete standalone dependency present: {name}")
    print("Exact installed CPU feature-only wheel and 8 runtime pins verified; no legacy modules/assets in wheel.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(2)
    verify(sys.argv[1])
