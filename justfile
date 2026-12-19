# Default: list available recipes
default:
    @just --list

# Bump version (patch, minor, major, alpha, beta, rc, etc.), commit, and tag
# Usage: just release patch
release part="patch":
    #!/usr/bin/env bash
    set -euo pipefail

    # 1. Fail early if there are uncommitted changes
    if ! git diff --quiet || ! git diff --cached --quiet; then
        echo "Error: working tree has uncommitted changes. Commit or stash them first." >&2
        exit 1
    fi

    # 2. Bump version via uv and capture the new version string
    uv version --bump "{{part}}"
    version="$(uv version --short)"
    tag="v${version}"

    # 3. Commit and create an annotated tag
    git add pyproject.toml uv.lock
    git commit -m "chore: release ${tag}"
    git tag -a "${tag}" -m "Release ${tag}"

    echo "Released ${tag}. Run 'git push && git push origin ${tag}' when ready."
