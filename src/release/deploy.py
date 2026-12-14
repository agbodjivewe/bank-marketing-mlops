"""Déploiement effectif du modèle approuvé : image Docker → minikube → Kubernetes.

Appelé UNIQUEMENT par l'Agent Release (src/agents/release_agent.py), après la vérification
du Quality Gate, de l'approbation humaine et du SHA-256. Aucun autre agent ne touche à
Kubernetes (moindre privilège).

Étapes :
1. docker build de l'image (docker/serving.Dockerfile), étiquetée avec l'empreinte du modèle ;
2. minikube image load : l'image est chargée dans le cluster local (pas de registre) ;
3. kubectl apply du namespace puis du Deployment et du Service (k8s/) ;
4. kubectl rollout status : on attend que le pod soit prêt. Le service revérifie lui-même
   l'empreinte au démarrage : un modèle différent ne devient jamais « prêt ».

Les commandes sont lancées sans shell (liste d'arguments) et kubectl vise explicitement
le contexte KUBE_CONTEXT (défaut : minikube), jamais un autre cluster par erreur.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from string import Template
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
NAMESPACE = "bank-mlops"
DEPLOYMENT = "bank-mlops-serving"
IMAGE_NAME = "bank-mlops-serving"
DOCKERFILE = "docker/serving.Dockerfile"
MANIFEST = REPO_ROOT / "k8s" / "serving.yaml"
NAMESPACE_MANIFEST = "k8s/namespace.yaml"


class DeploymentError(RuntimeError):
    """Une étape du déploiement a échoué."""


def run_command(cmd: List[str], input_text: Optional[str] = None, timeout: int = 900) -> str:
    executable = shutil.which(cmd[0])
    if executable is None:
        raise DeploymentError(f"Commande introuvable : {cmd[0]}")
    try:
        proc = subprocess.run([executable, *cmd[1:]], input=input_text, capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, cwd=REPO_ROOT)
    except subprocess.TimeoutExpired as exc:
        raise DeploymentError(f"Délai dépassé : {' '.join(cmd[:3])}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        raise DeploymentError(f"Échec de « {' '.join(cmd[:3])} » : {' | '.join(detail)}")
    return proc.stdout


def render_manifest(image: str, model_sha256: str) -> str:
    return Template(MANIFEST.read_text(encoding="utf-8")).substitute(
        IMAGE=image, MODEL_SHA256=model_sha256)


def deploy_model(model_path: Path, model_sha256: str) -> str:
    """Construit, charge et déploie l'image du modèle approuvé. Renvoie l'étiquette de l'image."""
    try:
        context_path = Path(model_path).resolve().relative_to(REPO_ROOT)
    except ValueError as exc:
        raise DeploymentError("Le modèle à déployer doit se trouver dans le dépôt "
                              "(artifacts/release/<run_id>/).") from exc

    context = os.getenv("KUBE_CONTEXT", "minikube")
    image = f"{IMAGE_NAME}:{model_sha256[:12]}"
    kubectl = ["kubectl", "--context", context]

    run_command(["docker", "build", "-f", DOCKERFILE,
                 "--build-arg", f"MODEL_FILE={context_path.as_posix()}",
                 "--build-arg", f"MODEL_SHA256={model_sha256}",
                 "-t", image, "."])
    run_command(["minikube", "image", "load", image])
    run_command([*kubectl, "apply", "-f", NAMESPACE_MANIFEST])
    run_command([*kubectl, "apply", "-f", "-"], input_text=render_manifest(image, model_sha256))
    run_command([*kubectl, "-n", NAMESPACE, "rollout", "status",
                 f"deployment/{DEPLOYMENT}", "--timeout=180s"])
    return image
