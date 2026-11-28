"""Permet de lancer les scripts sans `pip install -e .` (ajoute src/ au chemin)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
