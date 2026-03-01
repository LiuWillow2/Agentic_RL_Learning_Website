from __future__ import annotations

import sys
from pathlib import Path


def get_repo_root() -> Path:
    """
    Resolve repo root from this file location.
    Expected path: repo_root/src/app/lib/paths.py
    """
    return Path(__file__).resolve().parents[3]


def ensure_repo_root_on_syspath() -> Path:
    """
    Make `import src.*` work reliably in Streamlit pages.
    Returns the repo root path.
    """
    repo_root = get_repo_root()
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    return repo_root

