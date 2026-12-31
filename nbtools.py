"""Write and execute notebooks."""
import json, sys, time, pathlib, nbformat
from nbclient import NotebookClient
S = pathlib.Path(__file__).resolve().parent
def write_nb(name, cells):
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
          "cells": [dict(cell_type=t, id=f"c{i:02d}", metadata={}, source=x.strip("\n").splitlines(True), **({} if t == "markdown" else {"execution_count": None, "outputs": []})) for i, (t, x) in enumerate(cells)]}
    (S / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1))
def run_nb(name, timeout=14400):
    n = nbformat.read(S / name, as_version=4); t = time.time()
    c = NotebookClient(n, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(S)}})
    try: c.execute()
    finally: nbformat.write(n, S / name)
    return round(time.time() - t)
