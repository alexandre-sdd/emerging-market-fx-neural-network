import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager

checkout = Path(sys.argv[1])
destination = Path(sys.argv[2])
source = checkout / 'notebooks/3mo_fx_results.ipynb'
notebook = nbformat.read(source, as_version=4)
nbformat.validate(notebook)
for cell in notebook.cells:
    if cell.cell_type == 'code':
        cell.outputs = []
        cell.execution_count = None
start = time.monotonic()
last = None

def beginning(cell, cell_index):
    global last
    if cell.cell_type == 'code':
        last = time.monotonic()
        print(f"start cell index {cell_index} [{cell.id}] at {last - start:.2f}s", flush=True)

def finished(cell, cell_index, execute_reply):
    print(f"done cell index {cell_index} status={execute_reply['content']['status']} duration={time.monotonic() - last:.2f}s", flush=True)

print(f"driver={sys.executable} FX_ROOT={os.environ['FX_ROOT']} source={source}", flush=True)
manager = AsyncKernelManager(kernel_name='python3')
print(f"kernel argv={manager.kernel_spec.argv}", flush=True)
client = NotebookClient(notebook, km=manager, kernel_name='python3', timeout=900, record_timing=True,
                        on_cell_start=beginning, on_cell_executed=finished)
try:
    client.execute(cwd=str(checkout))
finally:
    nbformat.write(notebook, destination)
    print(f"saved execution state to {destination}, duration {time.monotonic() - start:.2f}s", flush=True)
