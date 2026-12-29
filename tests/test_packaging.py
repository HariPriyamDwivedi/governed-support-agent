"""Static checks on the image, the lockfile and CI. Tests can't run Docker;
CI builds the image and talks to it for real."""

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = ROOT / "Dockerfile"


def test_image_runs_as_non_root_with_a_healthcheck():
    text = DOCKERFILE.read_text()
    runtime = text[text.rindex("\nFROM ") :]
    assert re.search(r"^USER 10001", runtime, re.M)
    assert re.search(r"^HEALTHCHECK", runtime, re.M) and "/health" in runtime
    assert "--require-hashes" in text
    assert '"--workers", "1"' in runtime  # placeholders and rate limits live in memory


def test_only_named_paths_are_copied_into_the_image():
    assert not re.search(r"^(COPY|ADD) (--\S+ )*\. ", DOCKERFILE.read_text(), re.M)


def test_dockerignore_keeps_secrets_and_state_out():
    ignored = set((ROOT / ".dockerignore").read_text().split())
    assert {".env", ".git", ".venv", ".secret", ".audit", ".traces", "**/*.sqlite*"} <= ignored


def test_lockfile_is_hashed_and_covers_runtime_deps():
    lock = (ROOT / "requirements.lock").read_text()
    pins = re.split(r"^(?=[a-z0-9])", lock, flags=re.M | re.I)[1:]
    assert len(pins) > 50 and all("--hash=sha256:" in pin for pin in pins)
    locked = {re.match(r"[\w.-]+", pin).group(0).lower().replace("_", "-") for pin in pins}
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    assert {re.match(r"[\w.-]+", d).group(0).lower().replace("_", "-") for d in deps} <= locked


def test_compose_works_without_env_file():
    api = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["api"]
    assert api["env_file"] == [{"path": ".env", "required": False}]
    assert api["read_only"] is True and api["cap_drop"] == ["ALL"]
    assert api["ports"] == ["127.0.0.1:8000:8000"]  # not open to the network by default


def test_the_database_is_reachable_only_from_the_api():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    assert compose["networks"]["storage"] == {"internal": True}
    assert set(compose["services"]) == {"api", "postgres"}
    postgres = compose["services"]["postgres"]
    assert "ports" not in postgres and postgres["networks"] == ["storage"]


def test_ci_runs_tests_evals_security_and_docker_smoke():
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    assert ci["permissions"] == {"contents": "read"}
    assert set(ci["jobs"]) == {"test", "security", "docker"}
    steps = {name: " ".join(str(s) for s in job["steps"]) for name, job in ci["jobs"].items()}
    assert "pytest" in steps["test"] and "evals.run" in steps["test"]
    assert "gitleaks" in steps["security"] and "pip-audit" in steps["security"]
    assert "docker compose up" in steps["docker"] and "/chat" in steps["docker"]


def test_ci_actions_are_pinned_to_commits():
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    uses = re.findall(r"uses: (\S+)", text)
    assert uses and all(re.search(r"@[0-9a-f]{40}$", u) for u in uses)
