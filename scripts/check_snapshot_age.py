"""Stop a release that would ship an outdated data/catalog-snapshot.json.

Until a key is set, the snapshot is the node list: it decides which models a new user finds and what
price badge each node shows. This runs when publishing and not in the tests, because a check that
turns red by itself after a week has no place there.

    python scripts/check_snapshot_age.py [--max-age-days 7] [path]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULT_SNAPSHOT = Path(__file__).resolve().parent.parent / "data" / "catalog-snapshot.json"
MAX_AGE_DAYS = 7.0
# A clock that is slightly off is fine; a date well in the future means the field is wrong.
MAX_SKEW_DAYS = 1.0


def problem(path: Path, *, now: float, max_age_days: float = MAX_AGE_DAYS) -> str | None:
    """Why the snapshot must not be released, or None when it is recent enough."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return f"{path.name} cannot be read: {error}"
    fetched_at = data.get("fetchedAt") if isinstance(data, dict) else None
    if isinstance(fetched_at, bool) or not isinstance(fetched_at, (int, float)):
        return f"{path.name} has no fetchedAt time"
    if not data.get("items"):
        return f"{path.name} lists no models"
    age_days = (now - fetched_at) / 86400
    if age_days > max_age_days:
        return f"{path.name} is {age_days:.1f} days old; the limit is {max_age_days:g}"
    if age_days < -MAX_SKEW_DAYS:
        return f"{path.name} claims to be from {-age_days:.1f} days in the future"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that the catalogue snapshot is recent enough to release.")
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--max-age-days", type=float, default=MAX_AGE_DAYS)
    options = parser.parse_args(argv)
    found = problem(options.path, now=time.time(), max_age_days=options.max_age_days)
    if found is None:
        print(f"{options.path.name} is recent enough to release")
        return 0
    print(
        f"{found}. Refresh it with scripts/update_snapshot.py, run scripts/render_docs.py, and commit both.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
