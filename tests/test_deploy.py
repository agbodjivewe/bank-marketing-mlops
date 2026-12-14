"""Tests du déploiement (commandes Docker/kubectl simulées : la CI n'a pas de cluster)."""

from pathlib import Path

import pytest
import yaml

from src.release import deploy

SHA = "ab" * 32


def test_deploy_runs_build_load_apply_rollout_in_order(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(deploy, "run_command",
                        lambda cmd, input_text=None, timeout=900: calls.append((cmd, input_text)) or "")
    model = deploy.REPO_ROOT / "artifacts" / "release" / "run-1" / "model.joblib"

    image = deploy.deploy_model(model, SHA)

    assert image == f"bank-mlops-serving:{SHA[:12]}"
    steps = [cmd[:2] if cmd[0] != "kubectl" else cmd[3:5] for cmd, _ in calls]
    assert steps == [["docker", "build"], ["minikube", "image"], ["apply", "-f"],
                     ["apply", "-f"], ["-n", "bank-mlops"]]
    build = calls[0][0]
    assert "MODEL_FILE=artifacts/release/run-1/model.joblib" in build
    assert f"MODEL_SHA256={SHA}" in build
    assert all(cmd[1:3] == ["--context", "minikube"] for cmd, _ in calls if cmd[0] == "kubectl")
    assert SHA in calls[3][1]  # manifeste envoyé à kubectl avec l'empreinte


def test_model_outside_the_repository_is_refused(tmp_path) -> None:
    with pytest.raises(deploy.DeploymentError, match="dans le dépôt"):
        deploy.deploy_model(tmp_path / "model.joblib", SHA)


def test_failed_command_raises_a_deployment_error(monkeypatch) -> None:
    monkeypatch.setattr(deploy.shutil, "which", lambda name: None)
    with pytest.raises(deploy.DeploymentError, match="introuvable"):
        deploy.run_command(["kubectl", "version"])


def test_rendered_manifest_is_secure_and_complete() -> None:
    documents = list(yaml.safe_load_all(deploy.render_manifest("img:tag", SHA)))
    deployment = next(d for d in documents if d["kind"] == "Deployment")
    pod = deployment["spec"]["template"]["spec"]
    container = pod["containers"][0]

    assert container["image"] == "img:tag"
    assert {"name": "MODEL_SHA256", "value": SHA} in container["env"]
    assert pod["automountServiceAccountToken"] is False
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert container["readinessProbe"]["httpGet"]["path"] == "/health"
    assert "limits" in container["resources"]
    assert {d["kind"] for d in documents} == {"Deployment", "Service"}
