"""Runtime environment check. Every entry point calls check_environment() first.

It compares the installed version of each package pinned in requirements.txt
with its pin, and checks that torch is the CUDA 12.4 build. Any mismatch
raises immediately, so a run cannot proceed on a different stack than the
one recorded.
"""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"
EXPECTED_TORCH_CUDA = "12.4"


def read_pins(path=REQUIREMENTS):
    """Return {package: version} from lines of the form name==version."""
    pins = {}
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        name, sep, pinned = line.partition("==")
        if not sep:
            raise ValueError(f"not an exact pin in {path.name}: {raw!r}")
        pins[name.strip()] = pinned.strip()
    return pins


def check_environment():
    """Raise RuntimeError on any mismatch; otherwise return the checked versions."""
    problems = []
    found = {}
    for name, pinned in read_pins().items():
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            problems.append(f"{name}: not installed, requirements.txt pins {pinned}")
            continue
        # Exact string match, so a different build such as 2.6.0+cu118 also fails.
        if found[name] != pinned:
            problems.append(f"{name}: installed {found[name]}, requirements.txt pins {pinned}")

    # Imported here rather than at the top, so importing this module stays cheap.
    import torch

    found["torch.version.cuda"] = torch.version.cuda
    if torch.version.cuda != EXPECTED_TORCH_CUDA:
        problems.append(f"torch CUDA build: {torch.version.cuda}, expected {EXPECTED_TORCH_CUDA}")

    if problems:
        raise RuntimeError("environment does not match requirements.txt:\n  " + "\n  ".join(problems))
    return found


if __name__ == "__main__":
    for key, value in check_environment().items():
        print(f"{key}: {value}")