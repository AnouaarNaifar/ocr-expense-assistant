"""Configuration pytest : rend les modules de `src/` importables par leur nom nu.

Même convention que le reste du projet (`sys.path.insert(0, ROOT / "src")`), pour que
les tests fassent `from cleaning import ...` comme `build_db.py` / `pipeline.py`.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
