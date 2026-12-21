"""Run notebooks top to bottom and save the results in notebooks/executed/ (widgets shown as plain text).

    python scripts/run_notebooks.py          # all of them
    python scripts/run_notebooks.py 03 05    # only those whose name starts with 03 or 05

Notebooks 1 to 5 also write their headline numbers to results/*.json, which notebook 6 reads.
"""

import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

os.environ["WORKSPACE_STATIC"] = "1"
root = Path(__file__).parent.parent / "notebooks"
(root / "executed").mkdir(exist_ok=True)
wanted = sys.argv[1:]
for path in sorted(root.glob("0*.ipynb")):
    if wanted and not any(path.name.startswith(w) for w in wanted):
        continue
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(root)}}).execute()
    nbformat.write(nb, root / "executed" / path.name)
    print("ran", path.name, flush=True)
