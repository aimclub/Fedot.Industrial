"""Create a disposable source distribution input without changing the release pin."""
import shutil
import sys
from pathlib import Path

from .loading import default_root, load_compatibility


def stage_candidate(destination: Path) -> None:
    root = default_root()
    policy = load_compatibility()
    if policy.issues:
        raise ValueError(policy.issues)
    current = policy.value.current.requirement_url
    candidate = policy.value.profile("candidate").requirement_url
    project = (root / "pyproject.toml").read_text(encoding="utf-8")
    if project.count(current) != 1:
        raise ValueError("Expected exactly one current FEDOT pin")
    destination.mkdir(exist_ok=False)
    for name in ("README_en.rst", "LICENSE.md"):
        shutil.copyfile(root / name, destination / name)
    for folder in ("fedot_ind", "packages"):
        shutil.copytree(root / folder, destination / folder,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", "build", "dist"))
    (destination / "pyproject.toml").write_text(project.replace(current, candidate), encoding="utf-8")


if __name__ == "__main__":
    stage_candidate(Path(sys.argv[1]))
