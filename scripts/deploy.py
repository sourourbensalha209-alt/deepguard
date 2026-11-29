"""Déploiement continu de DeepGuard : staging → tests de fumée → production, avec rollback automatique.

    python scripts/deploy.py deploy  --env staging --tag sha-1a2b3c4      # déploie une version en staging
    python scripts/deploy.py promote --tag sha-1a2b3c4                    # staging OK → production
    python scripts/deploy.py rollback --env prod                          # revient à la version précédente
    python scripts/deploy.py status                                       # versions déployées et historique

Images : par défaut celles publiées par la CI sur GHCR (ghcr.io/<dépôt>-backend:<tag>).
Option --local : construit les images depuis le code (utile sans accès au registre).

Stratégie de rollback : après chaque déploiement, l'API doit passer /health puis scripts/smoke_test.py.
En cas d'échec, la version précédente de l'environnement est redéployée automatiquement et vérifiée,
et la commande se termine en erreur (la CI échoue, l'équipe est prévenue). L'historique est conservé
dans reports/deploy/state.json.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "reports" / "deploy" / "state.json"
REGISTRY = os.getenv("IMAGE_PREFIX", "ghcr.io/sourourbensalha209-alt/deepguard")
ENVS = {
    "staging": {"api_port": 8100, "web_port": 3100, "services": ["backend"]},
    "prod": {"api_port": 8000, "web_port": 3000, "services": ["backend", "frontend"]},
}


def sh(cmd, env=None, check=True):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})}, check=check).returncode


def load_state(path=STATE):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


def save_state(state, path=STATE):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(state, indent=2), encoding="utf-8")


class Deployer:
    """Logique de déploiement ; `run` exécute une commande (injectable pour les tests)."""

    def __init__(self, image_prefix=REGISTRY, local=False, run=sh, state_path=STATE):
        self.prefix = "deepguard" if local else image_prefix
        self.local = local
        self.run = run
        self.state_path = state_path

    def compose_env(self, env, tag):
        cfg = ENVS[env]
        return {
            "IMAGE_PREFIX": self.prefix,
            "TAG": tag,
            "API_PORT": str(cfg["api_port"]),
            "WEB_PORT": str(cfg["web_port"]),
            "DEPLOY_ENV": env,
        }

    def compose(self, env, tag, *args):
        cmd = ["docker", "compose", "-p", f"deepguard-{env}", "-f", "docker-compose.deploy.yml", *args]
        return self.run(cmd, env=self.compose_env(env, tag), check=False)

    def build_local(self, tag):
        for service in ("backend", "frontend"):
            if (
                self.run(["docker", "build", "-t", f"deepguard-{service}:{tag}", f"./{service}"], check=False)
                != 0
            ):
                raise RuntimeError(f"Construction de l'image {service} impossible")

    def up_and_check(self, env, tag):
        cfg = ENVS[env]
        if not self.local and self.compose(env, tag, "pull", *cfg["services"]) != 0:
            return False, "images introuvables dans le registre"
        if self.compose(env, tag, "up", "-d", "--wait", *cfg["services"]) != 0:
            return False, "les conteneurs n'ont pas démarré (healthcheck)"
        api = f"http://localhost:{cfg['api_port']}"
        web = f"http://localhost:{cfg['web_port']}" if "frontend" in cfg["services"] else "http://localhost:9"
        if self.run([sys.executable, "scripts/smoke_test.py", api, web], check=False) != 0:
            return False, "tests de fumée en échec"
        return True, "ok"

    def deploy(self, env, tag):
        state = load_state(self.state_path)
        current = state.get(env, {})
        previous = current.get("current")
        if self.local:
            self.build_local(tag)
        ok, reason = self.up_and_check(env, tag)
        record = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "tag": tag, "result": reason}
        history = current.get("history", []) + [record]
        if ok:
            state[env] = {"current": tag, "previous": previous, "history": history[-20:]}
            save_state(state, self.state_path)
            print(f"\n✔ {env} : version {tag} déployée et vérifiée.")
            return True
        print(f"\n✘ {env} : échec du déploiement de {tag} ({reason}).")
        if previous and previous != tag:
            print(f"↩ Rollback automatique vers {previous}…")
            rb_ok, rb_reason = self.up_and_check(env, previous)
            history.append({"time": record["time"], "tag": previous, "result": f"rollback : {rb_reason}"})
            print(f"{'✔' if rb_ok else '✘'} Rollback vers {previous} : {rb_reason}")
        else:
            print("Aucune version précédente : arrêt de l'environnement.")
            self.compose(env, tag, "down")
        state[env] = {"current": previous, "previous": current.get("previous"), "history": history[-20:]}
        save_state(state, self.state_path)
        return False

    def promote(self, tag):
        """Continuous Delivery : la production ne reçoit que des versions validées en staging."""
        if not self.deploy("staging", tag):
            print("Promotion annulée : la version a échoué en staging, la production n'est pas modifiée.")
            return False
        return self.deploy("prod", tag)

    def rollback(self, env):
        state = load_state(self.state_path).get(env, {})
        previous = state.get("previous")
        if not previous:
            print(f"Aucune version précédente connue pour {env}.")
            return False
        print(f"Rollback manuel de {env} : {state.get('current')} → {previous}")
        return self.deploy(env, previous)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["deploy", "promote", "rollback", "status"])
    ap.add_argument("--env", choices=list(ENVS), default="staging")
    ap.add_argument("--tag", help="version des images (ex. sha-1a2b3c4, latest)")
    ap.add_argument(
        "--local", action="store_true", help="construire les images depuis le code au lieu de GHCR"
    )
    args = ap.parse_args()

    if args.action == "status":
        print(json.dumps(load_state(), indent=2, ensure_ascii=False))
        return
    deployer = Deployer(local=args.local)
    if args.action == "rollback":
        ok = deployer.rollback(args.env)
    else:
        if not args.tag:
            ap.error("--tag est requis")
        ok = deployer.promote(args.tag) if args.action == "promote" else deployer.deploy(args.env, args.tag)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
