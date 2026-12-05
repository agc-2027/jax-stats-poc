"""Apply our patches to the vendored dependencies (idempotent).

Every `patches/<name>/*.patch` is applied, in order, to the submodule `external/<name>`. A patch that is already
applied is skipped; one that applies neither forwards nor backwards is an error (the submodule moved: update the
patch). Run by `pixi run patch`, which every other task depends on.
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def git_apply(repo, patch, *flags):
    return subprocess.run(["git", "-C", str(repo), "apply", *flags, str(patch)], capture_output=True, text=True)


def main():
    for patch_dir in sorted(p for p in (HERE / "patches").iterdir() if p.is_dir()):
        repo = HERE / "external" / patch_dir.name
        if not (repo / ".git").exists():
            sys.exit(f"{repo} is missing: run `git submodule update --init` first")
        for patch in sorted(patch_dir.glob("*.patch")):
            name = f"{patch_dir.name}/{patch.name}"
            if git_apply(repo, patch, "--reverse", "--check").returncode == 0:
                print(f"already applied: {name}")
            elif (check := git_apply(repo, patch, "--check")).returncode == 0:
                git_apply(repo, patch)
                print(f"applied: {name}")
            else:
                sys.exit(f"cannot apply {name}:\n{check.stderr}")


if __name__ == "__main__":
    main()
