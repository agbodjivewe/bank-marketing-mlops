"""Déposer un nouveau jeu de données dans MinIO (étape 1 de la chaîne du cahier des charges).

    python -m src.data.deposit data/raw/bank.csv
    python -m src.orchestration.run pipeline --raw s3://datasets/incoming/bank.csv

Le fichier est envoyé dans datasets/incoming/<nom>.csv ; l'Agent Data le télécharge,
le valide, calcule son SHA-256 et le range dans datasets/raw/<sha>/.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

from src.storage import minio_client

SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+\.csv$")


def deposit(path: Path | str) -> str:
    """Envoie le CSV dans datasets/incoming/ et renvoie son URI s3://."""
    path = Path(path)
    if not path.is_file() or not SAFE_NAME.fullmatch(path.name):
        raise ValueError("Fichier CSV introuvable ou nom invalide (lettres, chiffres, . _ - seulement).")
    bucket = os.getenv("MINIO_BUCKET_DATASETS", "datasets")
    minio_client.upload_file(bucket, f"incoming/{path.name}", path, content_type="text/csv")
    return f"s3://{bucket}/incoming/{path.name}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dépose un dataset CSV dans MinIO (datasets/incoming/).")
    parser.add_argument("path")
    print(deposit(parser.parse_args().path))
