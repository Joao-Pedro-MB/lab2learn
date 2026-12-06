"""Shared helpers for constructing and deterministically executing lab2learn notebooks."""

from __future__ import annotations

import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_SLUG = "Joao-Pedro-MB/lab2learn"
BRANCH = "master"
PAGES_URL = "https://joao-pedro-mb.github.io/lab2learn/"


def md(text: str) -> NotebookNode:
    """Create a trimmed Markdown cell."""
    return new_markdown_cell(text.strip() + "\n")


def code(source: str) -> NotebookNode:
    """Create a trimmed Python code cell."""
    return new_code_cell(source.strip() + "\n")


def header_cell(
    *,
    title: str,
    pillar: str,
    rel_path: str,
    legacy_origin: str,
    read_time: str,
    web_tab: str,
    summary: str,
) -> NotebookNode:
    """Top banner with 1-click Google Colab (`/blob/master/`) and Live Web Workbench links."""
    colab_url = f"https://colab.research.google.com/github/{REPO_SLUG}/blob/{BRANCH}/{rel_path}"
    colab_badge = (
        f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url})"
    )
    web_badge = (
        f"[![Interactive Web Workbench](https://img.shields.io/badge/Interactive_Workbench-Launch_Live-2563EB.svg)]"
        f"({PAGES_URL}#{web_tab})"
    )
    return md(
        f"""
# {title}

{colab_badge} {web_badge}

> **Pillar:** {pillar} · **Estimated time:** {read_time} · **Stack:** Python 3.15 · DuckDB 2.0 · Polars 2.2 · RDFLib 7.6 · NetworkX 3.7  
> **Legacy Lineage:** Deepened & modernized from *{legacy_origin}*

{summary}

---
"""
    )


def bootstrap_cell() -> NotebookNode:
    """Universal setup cell working offline inside the repo AND in 1 click on Google Colab."""
    return code(
        """
# Works offline inside this repository AND with 1-click install on Google Colab!
import sys
from pathlib import Path

for candidate in (Path.cwd() / "src", Path.cwd().parent / "src", Path.cwd().parent.parent / "src"):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

try:
    import lab2learn
except ImportError:
    import subprocess

    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "git+https://github.com/Joao-Pedro-MB/lab2learn.git@master",
        ]
    )
    import lab2learn

import duckdb
import matplotlib.pyplot as plt
import numpy as np

lab2learn.plotting.apply_style()
print(f"Environment ready — lab2learn v{lab2learn.__version__}, DuckDB {duckdb.__version__}, NumPy {np.__version__}")
"""
    )


def exercise_cells(
    *,
    tier: str,
    title: str,
    prompt_md: str,
    solution_code: str,
    walkthrough_md: str,
) -> list[NotebookNode]:
    """Build a structured 3-cell exercise block: Spec -> Self-Graded Code -> Collapsible Walkthrough."""
    return [
        md(f"### {tier}: {title}\n\n{prompt_md}"),
        code(solution_code),
        md(
            f"<details>\n<summary><strong>Deep-Dive Walkthrough &amp; Why Naive Solutions Fail ({tier})</strong></summary>\n\n"
            f"{walkthrough_md.strip()}\n\n</details>"
        ),
    ]


def build_notebook(cells: list[NotebookNode]) -> NotebookNode:
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.15"}
    return nb


def execute_and_save_notebook(nb: NotebookNode, out_path: Path, timeout: int = 120) -> None:
    """Execute a notebook deterministically in its parent directory and save outputs cleanly."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prev_cwd = os.getcwd()
    try:
        os.chdir(out_path.parent)
        client = NotebookClient(
            nb,
            timeout=timeout,
            kernel_name="python3",
            resources={"metadata": {"path": str(out_path.parent)}},
        )
        client.execute()
    finally:
        os.chdir(prev_cwd)

    # Strip volatile execution timing metadata for clean deterministic git diffs
    for cell in nb.cells:
        if "execution" in cell.metadata:
            cell.metadata.pop("execution", None)

    nbformat.write(nb, out_path)
