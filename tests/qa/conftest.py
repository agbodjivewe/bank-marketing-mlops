"""Configuration Pytest pour les tests QA.

Ajoute la racine du dépôt au chemin Python, afin que les tests puissent
écrire `from src.qa.metrics import ...` sans modifier de fichier partagé.
"""
import sys
from pathlib import Path

RACINE_DEPOT = Path(__file__).resolve().parents[2]
if str(RACINE_DEPOT) not in sys.path:
    sys.path.insert(0, str(RACINE_DEPOT))