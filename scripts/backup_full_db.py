#!/usr/bin/env python3
"""
Monthly full-database backup (cron, 1st of the month).

Keeps exactly one full backup in data/backups/. Snapshots the database with
VACUUM INTO, checks the copy with PRAGMA quick_check, and only then replaces
the previous backup, so a damaged snapshot never overwrites a good one.

Usage:
    python scripts/backup_full_db.py [--db PATH] [--outdir PATH]
"""

import argparse
import logging
import sqlite3
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.database import DB_PATH

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def backup(db_path: str, outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    new = outdir / f"NBA_AI_full_backup_{date.today():%Y%m%d}.sqlite"
    tmp = outdir / f"{new.name}.tmp"
    tmp.unlink(missing_ok=True)

    logger.info("Snapshotting %s", db_path)
    src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    src.execute("VACUUM INTO ?", (str(tmp),))
    src.close()

    check = sqlite3.connect(f"file:{tmp}?mode=ro", uri=True)
    result = check.execute("PRAGMA quick_check").fetchone()[0]
    check.close()
    if result != "ok":
        tmp.unlink()
        raise RuntimeError(
            f"snapshot failed quick_check ({result}); kept the old backup"
        )

    tmp.rename(new)
    for old in outdir.glob("NBA_AI_full_backup_*.sqlite*"):
        if old != new:
            old.unlink()
    logger.info("Full backup: %s (%.1f GB)", new, new.stat().st_size / 1e9)
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--db", default=str(DB_PATH))
    parser.add_argument("--outdir", default=str(PROJECT_ROOT / "data" / "backups"))
    args = parser.parse_args()
    try:
        backup(args.db, Path(args.outdir))
    except Exception as e:
        logger.error("Full backup failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
