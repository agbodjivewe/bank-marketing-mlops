"""Déploiement effectif du modèle approuvé : image Docker → minikube → Kubernetes.

Appelé UNIQUEMENT par l'Agent Release (src/agents/release_agent.py), après la vérification
du Quality Gate, de l'approbation humaine et du SHA-256. Aucun autre agent ne touche à
Kubernetes (moindre privilège).

Étapes :
1. docker build de l'image (docker/serving.Dockerfile), étiquetée avec l'empreinte du modèle ;
2. minikube image load, puis PUSH vers le registre d'images du cluster (add-on
   « registry » de minikube, localhost:5000 vu du nœud). La copie locale portant le nom
   du registre est ensuite retirée : Kubernetes TIRE l'image depuis le registre
   (imagePullPolicy: Always). IMAGE_REGISTRY= (vide) désactive le registre ;
3. kubectl apply du namespace puis du Deployment et du Service (k8s/) ;
4. kubectl rollout status : déploiement progressif (2 répliques remplacées une par une,
   k8s/serving.yaml). Le service revérifie lui-même l'empreinte au démarrage : un modèle
   différent ne devient jamais « prêt ».
5. Si la nouvelle version n'est pas prête à temps : kubectl rollout undo (rollback
   automatique vers la version précédente), puis DeploymentError → le pipeline s'arrête
   et notifie. rollback() permet aussi un retour arrière manuel.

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
DEFAULT_REGISTRY = "localhost:5000"   # add-on registry de minikube : minikube addons enable registry


class DeploymentError(RuntimeError):
    """Une étape du déploiement a échoué."""


class RolledBackError(DeploymentError):
    """La nouvelle version n'a pas démarré ; l'ancienne a été rétablie."""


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


def render_manifest(image: str, model_sha256: str, pull_policy: str = "Never") -> str:
    return Template(MANIFEST.read_text(encoding="utf-8")).substitute(
        IMAGE=image, MODEL_SHA256=model_sha256, PULL_POLICY=pull_policy)


def _node_ctr(*args: str) -> List[str]:
    """Commande containerd (ctr) exécutée dans le nœud minikube."""
    return ["minikube", "ssh", "--", "sudo", "ctr", "-n=k8s.io", "images", *args]


def push_to_registry(local_image: str, registry: str) -> str:
    """Pousse l'image dans le registre du cluster et renvoie son nom complet."""
    remote = f"{registry}/{local_image}"
    run_command(_node_ctr("tag", "--force", f"docker.io/library/{local_image}", remote))
    run_command(_node_ctr("push", "--plain-http", remote))   # registre interne au cluster
    run_command(_node_ctr("rm", remote))                       # Kubernetes devra le tirer
    return remote


def deploy_model(model_path: Path, model_sha256: str) -> str:
    """Construit, charge et déploie l'image du modèle approuvé. Renvoie l'étiquette de l'image."""
    try:
        context_path = Path(model_path).resolve().relative_to(REPO_ROOT)
    except ValueError as exc:
        raise DeploymentError("Le modèle à déployer doit se trouver dans le dépôt "
                              "(artifacts/release/<run_id>/).") from exc

    image = f"{IMAGE_NAME}:{model_sha256[:12]}"
    registry = os.getenv("IMAGE_REGISTRY", DEFAULT_REGISTRY)
    kubectl = _kubectl()

    run_command(["docker", "build", "-f", DOCKERFILE,
                 "--build-arg", f"MODEL_FILE={context_path.as_posix()}",
                 "--build-arg", f"MODEL_SHA256={model_sha256}",
                 "-t", image, "."])
    run_command(["minikube", "image", "load", image])
    if registry:
        image, pull_policy = push_to_registry(image, registry), "Always"
    else:
        pull_policy = "Never"   # sans registre : image chargée directement dans le nœud
    run_command([*kubectl, "apply", "-f", NAMESPACE_MANIFEST])
    apply_and_wait(render_manifest(image, model_sha256, pull_policy))
    return image


def _kubectl() -> List[str]:
    return ["kubectl", "--context", os.getenv("KUBE_CONTEXT", "minikube")]


def _wait_rollout() -> None:
    run_command([*_kubectl(), "-n", NAMESPACE, "rollout", "status",
                 f"deployment/{DEPLOYMENT}", "--timeout=150s"])


def deployment_exists() -> bool:
    try:
        run_command([*_kubectl(), "-n", NAMESPACE, "get", f"deployment/{DEPLOYMENT}"])
    except DeploymentError:
        return False
    return True


def apply_and_wait(manifest: str) -> None:
    """Applique le manifeste et attend le déploiement progressif ; rollback s'il échoue."""
    had_previous = deployment_exists()
    run_command([*_kubectl(), "apply", "-f", "-"], input_text=manifest)
    try:
        _wait_rollout()
    except DeploymentError as exc:
        if not had_previous:
            raise DeploymentError(f"Premier déploiement en échec, rien à rétablir : {exc}") from exc
        run_command([*_kubectl(), "-n", NAMESPACE, "rollout", "undo", f"deployment/{DEPLOYMENT}"])
        _wait_rollout()
        raise RolledBackError(
            f"Nouvelle version non prête ({exc}) : rollback effectué, "
            "la version précédente est de nouveau servie.") from exc


def rollback() -> None:
    """Retour arrière manuel vers la révision précédente du Deployment."""
    if not deployment_exists():
        raise DeploymentError("Aucun déploiement à annuler.")
    run_command([*_kubectl(), "-n", NAMESPACE, "rollout", "undo", f"deployment/{DEPLOYMENT}"])
    _wait_rollout()
