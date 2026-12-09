"""Execute the existing notebook with this interpreter and atomically save the outputs."""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = HERE / ".packages"
if LOCAL.is_dir():
    sys.path.insert(0, str(LOCAL))
    os.environ["PYTHONPATH"] = os.pathsep.join([str(LOCAL), os.environ.get("PYTHONPATH", "")])
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".review" / "matplotlib"))
os.environ.setdefault("JUPYTER_RUNTIME_DIR", str(HERE / ".review" / "jupyter"))
os.environ.setdefault("IPYTHONDIR", str(HERE / ".review" / "ipython"))

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient


def log_cell(cell, cell_index, **_):
    if cell.cell_type == "code":
        print(f"Running notebook cell {cell_index + 1}: {cell.source.splitlines()[0]}", flush=True)


def main():
    notebook_path = HERE / "train_and_evaluate_classifiers.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    print(f"Starting a Jupyter kernel for {notebook_path.name}.", flush=True)
    with tempfile.TemporaryDirectory(dir=HERE / ".review") as directory:
        spec = Path(directory) / "evaluation-python"
        spec.mkdir()
        (spec / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Python 3 (model evaluation execution)", "language": "python",
        }), encoding="utf-8")
        manager = KernelManager(kernel_name="evaluation-python",
                                kernel_spec_manager=KernelSpecManager(kernel_dirs=[directory]))
        client = NotebookClient(notebook, km=manager, timeout=3600, startup_timeout=45, on_cell_start=log_cell,
                                resources={"metadata": {"path": str(HERE)}})
        try:
            client.execute(cwd=str(HERE))
        except Exception:
            nbformat.write(notebook, HERE / ".review" / "failed_execution.ipynb")
            raise
    nbformat.validate(notebook)
    temp = notebook_path.with_suffix(".ipynb.tmp")
    nbformat.write(notebook, temp)
    temp.replace(notebook_path)
    print("Saved the executed notebook.", flush=True)


if __name__ == "__main__":
    (HERE / ".review").mkdir(exist_ok=True)
    main()
