"""Release automatique juste après l'approbation humaine (option, désactivée par défaut).

Activée par la variable d'environnement AUTO_RELEASE=1 au lancement de l'API. Quand un humain
clique « Approuver » dans l'interface, l'API démarre la phase 2 dans un processus séparé :

    python -m src.orchestration.run release --run-id <run_id> --artifacts-dir <dossier>

Ce qui ne change pas :
- l'humain reste la seule porte : rien ne part sans un clic « Approuver » (un rejet ne lance rien) ;
- la phase 2 revérifie tout (approval.json, empreinte du modèle, verdict) avant de déployer ;
- seul l'Agent Release touche Kubernetes, avec la cible RELEASE_TARGET héritée de l'API ;
- un verrou (release.lock, créé de façon exclusive) empêche de lancer deux déploiements du même run.

La sortie du processus est écrite dans reports/<run_id>/release.log ; la page « Pipeline en direct »
suit l'avancement comme pour un lancement manuel.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

LOCK_FILE = "release.lock"
LOG_FILE = "release.log"
ENABLED_VALUES = {"1", "true", "yes", "on"}


def enabled() -> bool:
    return os.getenv("AUTO_RELEASE", "").strip().lower() in ENABLED_VALUES


def launch(run_id: str, reports_dir: Path) -> Optional[subprocess.Popen]:
    """Démarre la phase 2 en arrière-plan. Renvoie None si désactivé ou déjà lancé."""
    if not enabled():
        return None
    folder = Path(reports_dir) / run_id
    try:
        fd = os.open(folder / LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None  # déjà lancé pour ce run
    os.close(fd)

    artifacts_dir = Path(reports_dir).parent
    command = [sys.executable, "-m", "src.orchestration.run", "release",
               "--run-id", run_id, "--artifacts-dir", str(artifacts_dir)]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    log = open(folder / LOG_FILE, "ab")  # fermé par le processus enfant à sa sortie
    try:
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                cwd=Path(__file__).resolve().parents[2])
    finally:
        log.close()  # le processus enfant garde sa propre copie du descripteur
