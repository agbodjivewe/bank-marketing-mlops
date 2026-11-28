"""Versionnement des données par empreinte SHA-256.

L'empreinte d'un fichier identifie de manière unique son contenu exact :
le moindre octet modifié produit une empreinte différente.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Union

CHUNK_SIZE: int = 1024 * 1024  # lecture par blocs de 1 Mo


def compute_sha256(file_path: Union[str, Path], chunk_size: int = CHUNK_SIZE) -> str:
    """Calcule l'empreinte SHA-256 (hexadécimale, 64 caractères) d'un fichier.

    Raises:
        FileNotFoundError: si le chemin n'existe pas ou n'est pas un fichier.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Le fichier '{file_path}' n'existe pas ou n'est pas un fichier.")

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "data/raw/bank-full.csv"
    print(compute_sha256(target))