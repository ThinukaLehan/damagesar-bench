"""Build the results archive for Zenodo: every run folder the paper cites, without BRIGHT's labels.

The archive holds per-building probe scores, per-event metrics, comparison tables, fold records and run
manifests. BRIGHT's labels are not redistributed (their licence follows each event's optical image), so
every table at building or tile level loses its label columns, and a check refuses to write the archive if
any label-like column is left. ``join_labels.py`` (written into the archive) joins the scores back to labels
that a user downloads from BRIGHT and turns into ``buildings.parquet`` with ``bench buildings``.

Event-level tables (counts of damaged buildings per event, AUROC, intervals) are kept: they are results of
the paper and appear in it.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# Run folders cited by the paper, matched by the part after the date (``<date>_<name>``).
PAPER_RUNS: tuple[str, ...] = (
    "p01-building-table",
    "p02-resolution-benchmark-v0",
    "p02b-resolution-benchmark-resume",
    "c07-c2-offsets",
    "p03-controls-and-imagenet-v0",
    "p04-more-encoders-and-thresholds",
    "p05-confound-controls",
    "b01-supervised-baseline",
    "b02-texture-baseline",
    "g01-gate1-c2-matched-pooling",
    "c301-c3-recalibration",
    "k01-locked-confirmatory-test",
    "k02-locked-features-web-vitl",
    "a1-fold-ledger",
    "a2-a3-a7-development-regime",
    "a2-a3-a7-locked-regime",
    "a4-a3-locked-saved-outputs",
    "a5-masked-placebo-control",
    "a8-offset-null",
    "a8-gate1-null-r100",
    "d3-within-event",
    "d3a-within-event",
    "r01-reproduce-paper",
)

KEEP_SUFFIXES = {".csv", ".json", ".md", ".parquet", ".txt", ".yaml"}
MAX_FILE_BYTES = 60_000_000
# Folders that hold encoder features or images, not results.
SKIP_PARTS = {"features", "feature_cache", "cache", "tiles", "figures_raw", "checkpoints"}

# A building- or tile-level table is one with any of these columns.
UNIT_COLS = {"instance_id", "tile_id", "building_id"}
# Column names that carry a label at building or tile level.
LABEL_RE = re.compile(r"(^y$|^y_|label|damag|destroy|intact|^positive|^n_pos|^class$|^cls$|^target$|^truth|^true_|^px_)", re.I)
# Columns that match LABEL_RE but hold no label.
LABEL_OK = {"labels_locked"}


class BundleError(ValueError):
    pass


@dataclass
class BundleReport:
    runs: dict[str, str] = field(default_factory=dict)          # run name -> source folder
    missing: list[str] = field(default_factory=list)
    files: list[dict] = field(default_factory=list)              # path, bytes, sha256, dropped columns
    skipped: list[str] = field(default_factory=list)


def label_columns(columns) -> list[str]:
    return [c for c in columns if LABEL_RE.search(str(c)) and c not in LABEL_OK]


def is_unit_level(columns) -> bool:
    return bool(UNIT_COLS & set(map(str, columns)))


def strip_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop label columns from a building- or tile-level table; leave event-level tables unchanged."""
    if not is_unit_level(df.columns):
        return df, []
    drop = label_columns(df.columns)
    out = df.drop(columns=drop)
    left = label_columns(out.columns)
    if left:
        raise BundleError(f"label-like columns left after stripping: {left}")
    return out, drop


def find_runs(runs_root: Path, names=PAPER_RUNS) -> tuple[dict[str, Path], list[str]]:
    """Latest dated folder for each run name (``YYYY-MM-DD_<name>``)."""
    found, missing = {}, []
    for name in names:
        hits = sorted(p for p in runs_root.glob(f"*_{name}") if p.is_dir()
                      and re.fullmatch(rf"\d{{4}}-\d{{2}}-\d{{2}}_{re.escape(name)}", p.name))
        if hits:
            found[name] = hits[-1]
        else:
            missing.append(name)
    return found, missing


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _copy_one(src: Path, dst: Path) -> list[str]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".parquet":
        df, dropped = strip_labels(pd.read_parquet(src))
        df.to_parquet(dst, index=False)
        return dropped
    if src.suffix == ".csv":
        df = pd.read_csv(src, low_memory=False)
        if is_unit_level(df.columns):
            df, dropped = strip_labels(df)
            df.to_csv(dst, index=False)
            return dropped
    shutil.copy2(src, dst)
    return []


def build_bundle(runs_root: str | Path, out_dir: str | Path, names=PAPER_RUNS,
                 allow_missing: bool = False) -> BundleReport:
    runs_root, out_dir = Path(runs_root), Path(out_dir)
    found, missing = find_runs(runs_root, names)
    if missing and not allow_missing:
        raise BundleError(f"run folders not found under {runs_root}: {missing}")
    rep = BundleReport(runs={k: str(v) for k, v in found.items()}, missing=missing)
    for name, folder in found.items():
        for src in sorted(folder.rglob("*")):
            if not src.is_file():
                continue
            rel = src.relative_to(folder)
            if (src.suffix.lower() not in KEEP_SUFFIXES or set(rel.parts[:-1]) & SKIP_PARTS
                    or src.stat().st_size > MAX_FILE_BYTES):
                rep.skipped.append(f"{folder.name}/{rel}")
                continue
            dst = out_dir / "runs" / folder.name / rel
            dropped = _copy_one(src, dst)
            rep.files.append({"path": str(dst.relative_to(out_dir)), "bytes": dst.stat().st_size,
                              "sha256": _sha256(dst), "label_columns_removed": dropped})
    check_bundle(out_dir)
    return rep


def check_bundle(out_dir: str | Path) -> None:
    """Refuse an archive in which any building- or tile-level table still has a label column."""
    for p in Path(out_dir).rglob("*"):
        if p.suffix == ".parquet":
            cols = pd.read_parquet(p).columns
        elif p.suffix == ".csv":
            cols = pd.read_csv(p, nrows=0).columns
        else:
            continue
        if is_unit_level(cols) and label_columns(cols):
            raise BundleError(f"{p}: label columns {label_columns(cols)}")


JOIN_SCRIPT = '''"""Join the archived per-building scores to BRIGHT labels that you download yourself.

1. Download BRIGHT (doi: 10.5194/essd-17-6217-2025) and its instance labels v2.3
   (doi: 10.5281/zenodo.19216381) from their original sources.
2. Build the building table with the DamageSAR-Bench toolkit
   (https://github.com/ThinukaLehan/damagesar-bench, doi: 10.5281/zenodo.25444370):
       bench buildings --labels <instance-label zip> --root <BRIGHT root> --out outputs
3. Run:  python join_labels.py <scores.parquet> outputs/buildings.parquet <out.parquet>

The join keys are event, tile_id and instance_id. Every score row must find exactly one building.
"""
import sys
import pandas as pd

KEYS = ["event", "tile_id", "instance_id"]


def main(scores_path, buildings_path, out_path):
    s = pd.read_parquet(scores_path)
    b = pd.read_parquet(buildings_path)
    cols = KEYS + [c for c in ("damaged", "destroyed", "class") if c in b.columns]
    j = s.merge(b[cols], on=KEYS, how="left", validate="many_to_one", indicator=True)
    lost = int((j["_merge"] != "both").sum())
    if lost:
        raise SystemExit(f"{lost} score rows found no building: check the BRIGHT version (v2.3)")
    j.drop(columns="_merge").to_parquet(out_path, index=False)
    print(f"wrote {out_path}: {len(j)} rows")


if __name__ == "__main__":
    main(*sys.argv[1:4])
'''


def write_extras(out_dir: str | Path, rep: BundleReport, code_doi: str, commit: str) -> None:
    out_dir = Path(out_dir)
    (out_dir / "join_labels.py").write_text(JOIN_SCRIPT)
    manifest = {"code_doi": code_doi, "commit": commit, "runs": rep.runs, "missing_runs": rep.missing,
                "files": rep.files, "skipped": rep.skipped,
                "labels": "not included; see README.md and join_labels.py"}
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    lines = [
        "# DamageSAR-Bench results archive",
        "",
        "Run outputs behind every number in the paper *DamageSAR-Bench: A Pre-Registered, Building-Level "
        "Benchmark of Frozen General-Purpose Vision Encoders for SAR Damage Classification on Unseen Disasters*.",
        "",
        f"* Code: doi:{code_doi} (built at commit {commit}).",
        "* Analysis plans: doi:10.5281/zenodo.24443763 (v1, frozen 22 Nov 2026) and "
        "doi:10.5281/zenodo.25252309 (v2, 16 Dec 2026).",
        "* `runs/<date>_<name>/`: one folder per run, as written by the notebooks of the same name in the code "
        "release (`fold_scores.parquet`: held-out probe score per building; `event_metrics.csv`; "
        "`comparisons.csv`; `probe_fits.csv`; `run_manifest.json`; `report.md`; and the Plan v2 outputs).",
        "* `MANIFEST.json`: SHA-256 of every file, the source run folders, and the label columns removed.",
        "",
        "## Labels are not included",
        "",
        "BRIGHT's labels follow the licence of each event's optical image (CC BY-NC 4.0 for the Maxar events, "
        "CC BY 4.0 for La Palma, NOAA imagery for Hawaii), so this archive does not redistribute them. Every "
        "building- or tile-level table had its label columns removed (listed per file in `MANIFEST.json`). "
        "Event-level counts and metrics, which the paper reports, are kept. To rejoin labels, download BRIGHT "
        "and its instance labels (v2.3) from their sources and run `join_labels.py` (instructions inside).",
        "",
        "## Licence",
        "",
        "CC BY-NC 4.0. The scores come from probes trained on labels that are partly CC BY-NC 4.0, so the "
        "archive keeps the non-commercial condition.",
        "",
        f"Runs not found when the archive was built: {', '.join(rep.missing) or 'none'}.",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n")
