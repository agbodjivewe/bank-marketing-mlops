"""Provenance d'un modèle pour le registre : version du code, auteur, date.

Le cahier des charges demande un registre de modèles avec « dataset, code, métriques,
auteur ». Le dataset et les métriques sont déjà dans training_result.json ; ce module
ajoute le code (commit Git) et l'auteur.

- En CI (GitHub Actions), GITHUB_SHA et GITHUB_ACTOR sont fournis par GitHub.
- En local, on interroge git ; PIPELINE_AUTHOR (dans .env) peut fixer l'auteur.
"""

from __future__ import annotations

import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> Optional[str]:
    """Lance une commande git en lecture seule ; None si git est absent ou échoue."""
    try:
        out = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                             text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def collect_provenance() -> Dict[str, object]:
    """Renvoie commit, état du code (modifié ou non), auteur et date d'entraînement."""
    commit = os.getenv("GITHUB_SHA") or _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    author = (os.getenv("PIPELINE_AUTHOR") or os.getenv("GITHUB_ACTOR")
              or _git("config", "user.name") or "inconnu")
    return {
        "git_commit": commit or "inconnu",
        # True : des fichiers suivis par git étaient modifiés au moment de l'entraînement,
        # le commit seul ne suffit donc pas à reproduire exactement le code.
        "code_modified": bool(status),
        "author": author,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }
