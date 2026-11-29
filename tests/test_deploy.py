"""Déploiement continu (scripts/deploy.py) : staging → prod, et rollback automatique en cas d'échec.

Docker n'est pas lancé : les commandes sont simulées (une version « mauvaise » échoue aux tests de fumée).
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("deploy", ROOT / "scripts/deploy.py")
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)


class FakeDocker:
    def __init__(self, bad=()):
        self.bad, self.commands, self.running = set(bad), [], {}

    def __call__(self, cmd, env=None, check=True):
        self.commands.append((cmd, env))
        if "smoke_test.py" in " ".join(cmd):
            port = cmd[-2].rsplit(":", 1)[1]
            tag = self.running.get(port)
            return 1 if tag in self.bad else 0
        if "up" in cmd:
            self.running[env["API_PORT"]] = env["TAG"]
        return 0


def make(tmp_path, bad=()):
    fake = FakeDocker(bad)
    return deploy.Deployer(
        image_prefix="ghcr.io/x/deepguard", run=fake, state_path=tmp_path / "state.json"
    ), fake


def test_promote_goes_through_staging_then_prod(tmp_path):
    d, fake = make(tmp_path)
    assert d.promote("sha-v1")
    state = deploy.load_state(tmp_path / "state.json")
    assert state["staging"]["current"] == "sha-v1" and state["prod"]["current"] == "sha-v1"
    ups = [env["DEPLOY_ENV"] for cmd, env in fake.commands if "up" in cmd]
    assert ups == ["staging", "prod"]
    pulls = [cmd for cmd, _ in fake.commands if "pull" in cmd]
    assert pulls and all("deepguard-staging" in c or "deepguard-prod" in c for c in pulls)


def test_failed_version_never_reaches_prod(tmp_path):
    d, fake = make(tmp_path, bad={"sha-bad"})
    assert d.promote("sha-v1")
    assert not d.promote("sha-bad")
    state = deploy.load_state(tmp_path / "state.json")
    assert state["prod"]["current"] == "sha-v1"  # la production n'a pas bougé
    assert state["staging"]["current"] == "sha-v1"  # staging est revenu à la version précédente (rollback)
    assert "rollback" in state["staging"]["history"][-1]["result"]


def test_failed_prod_deploy_rolls_back(tmp_path):
    d, fake = make(tmp_path)
    assert d.deploy("prod", "sha-v1")
    fake.bad.add("sha-v2")
    assert not d.deploy("prod", "sha-v2")
    assert fake.running["8000"] == "sha-v1"  # version précédente remise en service
    assert deploy.load_state(tmp_path / "state.json")["prod"]["current"] == "sha-v1"


def test_manual_rollback(tmp_path):
    d, fake = make(tmp_path)
    d.deploy("prod", "sha-v1")
    d.deploy("prod", "sha-v2")
    assert d.rollback("prod")
    assert fake.running["8000"] == "sha-v1"


def test_first_deploy_failure_stops_environment(tmp_path):
    d, fake = make(tmp_path, bad={"sha-bad"})
    assert not d.deploy("staging", "sha-bad")
    assert any("down" in cmd for cmd, _ in fake.commands)
