"""Run every notebook top to bottom and save the results in notebooks/executed/ (widgets shown as plain text)."""

import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

os.environ["THOUGHTS_STATIC"] = "1"
root = Path(__file__).parent.parent / "notebooks"
(root / "executed").mkdir(exist_ok=True)
for path in sorted(root.glob("0*.ipynb")):
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(root)}}).execute()
    nbformat.write(nb, root / "executed" / path.name)
    print("ran", path.name, flush=True)
