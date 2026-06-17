"""Pocket Quant — DEMO dashboard shim.

Sets POCKET_QUANT_DEMO=1 and runs signal_dashboard.py directly so Streamlit
hot-reload watches the real file (exec-based loading broke hot-reload).

Run via pocket-quant.bat (port 8502) with POCKET_QUANT_DEMO=1 in env, or:
  set POCKET_QUANT_DEMO=1
  .venv\Scripts\python.exe -m streamlit run signal_dashboard.py --server.port 8502
"""
import os
import runpy

os.environ["POCKET_QUANT_DEMO"] = "1"
runpy.run_path("signal_dashboard.py", run_name="__main__")
