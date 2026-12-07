"""requirements.txt (for conda/pip installs) must pin exactly what uv.lock pins."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGENERATE = ("regenerate it with: uv export --format requirements-txt --no-hashes "
              "--no-emit-project -o requirements.txt")


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def test_requirements_txt_matches_uv_lock():
    lock = {_norm(p["name"]): p["version"]
            for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"] if "version" in p}
    pins = {_norm(n): v for n, v in re.findall(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)",
                                               (ROOT / "requirements.txt").read_text(), re.M)}
    wrong = {n: (v, lock.get(n)) for n, v in pins.items() if lock.get(n) != v}
    assert not wrong, f"requirements.txt differs from uv.lock {wrong}; {REGENERATE}"
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    missing = [d for d in deps if _norm(re.split(r"[<>=!~\[; ]", d)[0]) not in pins]
    assert not missing, f"requirements.txt lacks {missing}; {REGENERATE}"
