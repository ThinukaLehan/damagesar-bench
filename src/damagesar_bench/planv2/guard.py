"""The Plan v2 record: Plan v2 analyses may run only after Plan v2 is deposited and tagged.

``docs/FREEZE.md`` keeps the v1 fields (read by ``freeze.py``) and gains three Plan v2 lines after the deposit::

    v2_date: 2026-12-17
    v2_tag: prereg-v2
    v2_doi: 10.5281/zenodo.1234567

``check_plan_v2`` refuses a Plan v2 run unless all of these hold:

1. the v1 freeze check passes (``freeze.check_freeze``): v1 record, tag ``prereg-freeze`` in this commit's history,
   ``freeze_date`` as recorded, no override variable;
2. the three Plan v2 fields are present, the DOI has the form ``10.<digits>/...``, the date is a date;
3. the Plan v2 tag exists, is an ancestor of the commit being run, and has the v1 tag as its own ancestor
   (Plan v2 came after v1);
4. today is on or after the Plan v2 date.

The check reads git only; it does not reach Zenodo.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ..config import EventsConfig
from ..freeze import DOI_RE, FreezeError, FreezeRecord, _git, check_freeze

V2_FIELDS = ("v2_date", "v2_tag", "v2_doi")


class PlanV2Error(RuntimeError):
    pass


@dataclass(frozen=True)
class PlanV2Record:
    date: date
    tag: str
    doi: str
    v1: FreezeRecord


def read_v2_fields(path: str | Path) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        raise PlanV2Error(f"no freeze record at {p}")
    vals: dict[str, str] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*(v2_date|v2_tag|v2_doi)\s*:\s*(\S+)\s*$", line)
        if m:
            vals[m.group(1)] = m.group(2)
    missing = [f for f in V2_FIELDS if not vals.get(f)]
    if missing:
        raise PlanV2Error(f"Plan v2 is not recorded in {p.name}: missing {missing} "
                          "(deposit Plan v2, then add v2_date, v2_tag and v2_doi)")
    if not DOI_RE.match(vals["v2_doi"]):
        raise PlanV2Error(f"v2_doi {vals['v2_doi']!r} is not a DOI (10.xxxx/...)")
    try:
        date.fromisoformat(vals["v2_date"])
    except ValueError:
        raise PlanV2Error(f"v2_date {vals['v2_date']!r} is not YYYY-MM-DD") from None
    return vals


def check_plan_v2(repo_root: str | Path, events: EventsConfig, today: date | None = None) -> PlanV2Record:
    """Raise ``PlanV2Error`` (or ``FreezeError`` for the v1 part) unless a Plan v2 run is allowed."""
    repo = Path(repo_root)
    v1 = check_freeze(repo, events, today)
    vals = read_v2_fields(repo / "docs" / "FREEZE.md")
    tag = vals["v2_tag"]
    if tag == v1.tag:
        raise PlanV2Error("v2_tag must differ from the v1 tag")
    if _git(repo, "rev-parse", "-q", "--verify", f"refs/tags/{tag}").returncode != 0:
        raise PlanV2Error(f"git tag {tag!r} not found (fetch tags: git fetch --tags)")
    if _git(repo, "merge-base", "--is-ancestor", tag, "HEAD").returncode != 0:
        raise PlanV2Error(f"tag {tag!r} is not an ancestor of this commit")
    if _git(repo, "merge-base", "--is-ancestor", v1.tag, tag).returncode != 0:
        raise PlanV2Error(f"tag {tag!r} does not contain the v1 tag {v1.tag!r}")
    d = date.fromisoformat(vals["v2_date"])
    today = today or date.today()
    if today < d:
        raise PlanV2Error(f"today {today} is before the Plan v2 date {d}")
    return PlanV2Record(d, tag, vals["v2_doi"], v1)


__all__ = ["PlanV2Error", "PlanV2Record", "check_plan_v2", "read_v2_fields", "FreezeError"]


# ---------------------------------------------------------------- A6: the encoder, pooling and probe code path

CODE_PATHS = ("src/damagesar_bench/encoders", "src/damagesar_bench/pooling", "src/damagesar_bench/probe")
# E6 (Plan v2): the only allowed change since the freeze is in the module docstring of probe/logistic.py.
ALLOWED_CHANGES = {"src/damagesar_bench/probe/logistic.py": (1, 14)}


def changed_lines(repo_root: str | Path, base: str, paths=CODE_PATHS) -> dict[str, list[int]]:
    """Lines changed in ``paths`` between ``base`` and the working tree: {file: [line numbers on either side]}."""
    out = _git(Path(repo_root), "diff", "-U0", base, "--", *paths)
    if out.returncode != 0:
        raise PlanV2Error(f"git diff failed: {out.stderr.strip()}")
    changed: dict[str, list[int]] = {}
    current = None
    for line in out.stdout.splitlines():
        if line.startswith("+++ "):
            current = line[6:] if line.startswith("+++ b/") else line[4:]
        elif line.startswith("--- ") and line[4:] != "/dev/null":
            current = line[6:] if line.startswith("--- a/") else line[4:]
        elif line.startswith("@@") and current:
            m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            a0, an, b0, bn = int(m.group(1)), int(m.group(2) or 1), int(m.group(3)), int(m.group(4) or 1)
            lines = list(range(a0, a0 + an)) + list(range(b0, b0 + bn))
            changed.setdefault(current, []).extend(lines or [a0])
    return changed


def assert_code_path_unchanged(repo_root: str | Path, base: str = "prereg-freeze", paths=CODE_PATHS,
                               allowed: dict[str, tuple[int, int]] = ALLOWED_CHANGES) -> dict[str, list[int]]:
    """Refuse a run whose encoder, pooling or probe code differs from the frozen commit (other than ``allowed``
    line ranges, inclusive)."""
    ch = changed_lines(repo_root, base, paths)
    bad = {f: ln for f, ln in ch.items()
           if f not in allowed or any(not (allowed[f][0] <= x <= allowed[f][1]) for x in ln)}
    if bad:
        raise PlanV2Error(f"encoder/pooling/probe code changed since {base}: {bad}")
    return ch
