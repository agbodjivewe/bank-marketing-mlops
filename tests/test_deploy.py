"""Tests du déploiement (commandes Docker/kubectl simulées : la CI n'a pas de cluster)."""

from pathlib import Path

import pytest
import yaml

from src.release import deploy

SHA = "ab" * 32


def _record(monkeypatch):
    calls = []
    monkeypatch.setattr(deploy, "run_command",
                        lambda cmd, input_text=None, timeout=900: calls.append((cmd, input_text)) or "")
    return calls


def test_deploy_builds_pushes_to_registry_and_rolls_out(monkeypatch) -> None:
    monkeypatch.delenv("IMAGE_REGISTRY", raising=False)
    calls = _record(monkeypatch)
    model = deploy.REPO_ROOT / "artifacts" / "release" / "run-1" / "model.joblib"

    image = deploy.deploy_model(model, SHA)

    assert image == f"localhost:5000/bank-mlops-serving:{SHA[:12]}"
    labels = []
    for cmd, _ in calls:
        if cmd[0] == "kubectl":
            labels.append(f"kubectl {cmd[5] if cmd[3] == '-n' else cmd[3]}")
        elif cmd[:2] == ["minikube", "ssh"]:
            labels.append(f"ctr {cmd[7]}")
        else:
            labels.append(" ".join(cmd[:2]))
    assert labels == ["docker build", "minikube image", "ctr tag", "ctr push", "ctr rm",
                      "kubectl apply", "kubectl get", "kubectl apply", "kubectl rollout"]
    build = calls[0][0]
    assert "MODEL_FILE=artifacts/release/run-1/model.joblib" in build
    assert f"MODEL_SHA256={SHA}" in build
    assert "--plain-http" in calls[3][0]
    assert all(cmd[1:3] == ["--context", "minikube"] for cmd, _ in calls if cmd[0] == "kubectl")
    manifest = calls[7][1]
    assert SHA in manifest and image in manifest and "imagePullPolicy: Always" in manifest


def test_deploy_without_registry_uses_the_loaded_image(monkeypatch) -> None:
    monkeypatch.setenv("IMAGE_REGISTRY", "")
    calls = _record(monkeypatch)
    model = deploy.REPO_ROOT / "artifacts" / "release" / "run-1" / "model.joblib"

    image = deploy.deploy_model(model, SHA)

    assert image == f"bank-mlops-serving:{SHA[:12]}"
    assert not any(cmd[:2] == ["minikube", "ssh"] for cmd, _ in calls)
    assert "imagePullPolicy: Never" in calls[-2][1]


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


def _fake_kubectl(monkeypatch, *, exists: bool, failing_status: int):
    """Simule kubectl : « get » réussit si exists, les failing_status premiers « rollout status » échouent."""
    calls = []
    state = {"status_calls": 0}

    def run(cmd, input_text=None, timeout=900):
        calls.append(cmd)
        if "get" in cmd and not exists:
            raise deploy.DeploymentError("NotFound")
        if "status" in cmd:
            state["status_calls"] += 1
            if state["status_calls"] <= failing_status:
                raise deploy.DeploymentError("exceeded its progress deadline")
        return ""

    monkeypatch.setattr(deploy, "run_command", run)
    return calls


def test_failed_rollout_is_rolled_back_automatically(monkeypatch) -> None:
    calls = _fake_kubectl(monkeypatch, exists=True, failing_status=1)

    with pytest.raises(deploy.RolledBackError, match="rollback effectué"):
        deploy.apply_and_wait("manifeste")

    assert any("undo" in cmd for cmd in calls)
    assert sum("status" in cmd for cmd in calls) == 2  # on attend aussi le retour de l'ancienne version


def test_first_deployment_failure_has_nothing_to_roll_back(monkeypatch) -> None:
    calls = _fake_kubectl(monkeypatch, exists=False, failing_status=1)

    with pytest.raises(deploy.DeploymentError, match="Premier déploiement") as info:
        deploy.apply_and_wait("manifeste")

    assert not isinstance(info.value, deploy.RolledBackError)
    assert not any("undo" in cmd for cmd in calls)


def test_manual_rollback_undoes_and_waits(monkeypatch) -> None:
    calls = _fake_kubectl(monkeypatch, exists=True, failing_status=0)
    deploy.rollback()
    assert any("undo" in cmd for cmd in calls) and "status" in calls[-1]


def test_rendered_manifest_is_a_progressive_rollout() -> None:
    documents = list(yaml.safe_load_all(deploy.render_manifest("img:tag", SHA)))
    spec = next(d for d in documents if d["kind"] == "Deployment")["spec"]
    assert spec["replicas"] >= 2
    assert spec["strategy"]["type"] == "RollingUpdate"
    assert spec["strategy"]["rollingUpdate"]["maxUnavailable"] == 0
    assert spec["revisionHistoryLimit"] >= 2
