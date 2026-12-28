"""The Plan v2 addendum record: A9-A11 may run only after the addendum is deposited and tagged.

``docs/FREEZE.md`` gains three lines after the deposit::

    addendum_date: 2026-12-28
    addendum_tag: prereg-v2-addendum
    addendum_doi: 10.5281/zenodo.25726156

``check_addendum`` refuses a run unless all of these hold:

1. the Plan v2 check passes (``planv2.guard.check_plan_v2``, which includes the v1 freeze check);
2. the three addendum fields are present, the DOI has the form ``10.<digits>/...``, the date is a date;
3. the addendum tag exists, is an ancestor of the commit being run, and has the Plan v2 tag as its own ancestor;
4. today is on or after the addendum date.

The check reads git only; it does not reach Zenodo.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ..config import EventsConfig
from ..freeze import DOI_RE, _git
from ..planv2.guard import PlanV2Record, check_plan_v2

FIELDS = ("addendum_date", "addendum_tag", "addendum_doi")


class AddendumError(RuntimeError):
    pass


@dataclass(frozen=True)
class AddendumRecord:
    date: date
    tag: str
    doi: str
    plan_v2: PlanV2Record


def read_addendum_fields(path: str | Path) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        raise AddendumError(f"no freeze record at {p}")
    vals: dict[str, str] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*(addendum_date|addendum_tag|addendum_doi)\s*:\s*(\S+)\s*$", line)
        if m:
            vals[m.group(1)] = m.group(2)
    missing = [f for f in FIELDS if not vals.get(f)]
    if missing:
        raise AddendumError(f"the Plan v2 addendum is not recorded in {p.name}: missing {missing} "
                            "(deposit the addendum, then add addendum_date, addendum_tag and addendum_doi)")
    if not DOI_RE.match(vals["addendum_doi"]):
        raise AddendumError(f"addendum_doi {vals['addendum_doi']!r} is not a DOI (10.xxxx/...)")
    try:
        date.fromisoformat(vals["addendum_date"])
    except ValueError:
        raise AddendumError(f"addendum_date {vals['addendum_date']!r} is not YYYY-MM-DD") from None
    return vals


def check_addendum(repo_root: str | Path, events: EventsConfig, today: date | None = None) -> AddendumRecord:
    """Raise ``AddendumError`` (or a Plan v2 / v1 error) unless an A9-A11 run is allowed."""
    repo = Path(repo_root)
    v2 = check_plan_v2(repo, events, today)
    vals = read_addendum_fields(repo / "docs" / "FREEZE.md")
    tag = vals["addendum_tag"]
    if tag in (v2.tag, v2.v1.tag):
        raise AddendumError("addendum_tag must differ from the v1 and Plan v2 tags")
    if _git(repo, "rev-parse", "-q", "--verify", f"refs/tags/{tag}").returncode != 0:
        raise AddendumError(f"git tag {tag!r} not found (fetch tags: git fetch --tags)")
    if _git(repo, "merge-base", "--is-ancestor", tag, "HEAD").returncode != 0:
        raise AddendumError(f"tag {tag!r} is not an ancestor of this commit")
    if _git(repo, "merge-base", "--is-ancestor", v2.tag, tag).returncode != 0:
        raise AddendumError(f"tag {tag!r} does not contain the Plan v2 tag {v2.tag!r}")
    d = date.fromisoformat(vals["addendum_date"])
    today = today or date.today()
    if today < d:
        raise AddendumError(f"today {today} is before the addendum date {d}")
    return AddendumRecord(d, tag, vals["addendum_doi"], v2)


__all__ = ["AddendumError", "AddendumRecord", "check_addendum", "read_addendum_fields"]
