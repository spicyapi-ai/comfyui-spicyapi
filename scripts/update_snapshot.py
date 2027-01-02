"""Refresh data/catalog-snapshot.json from the live API.

The snapshot matters before a user has set a key, and when the first start with a key cannot reach
the API in time; after that the node list comes from the live API or its cache. Run it before a
release, then render the docs from it:

    SPICY_API_KEY=sk-... python scripts/update_snapshot.py
    python scripts/render_docs.py

Publishing stops when the snapshot is more than a week old (scripts/check_snapshot_age.py).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from spicyapi_nodes import catalog  # noqa: E402
from spicyapi_nodes.client import close_shared_session  # noqa: E402


async def main() -> None:
    api_key = os.environ.get("SPICY_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("set SPICY_API_KEY")
    try:
        items = await catalog.fetch_live(api_key)
    finally:
        await close_shared_session()
    if not items:
        raise SystemExit("the API returned no models; refusing to write an empty snapshot")
    target = ROOT / "data" / "catalog-snapshot.json"
    with open(target, "w", encoding="utf-8") as handle:
        # ensure_ascii keeps the file pure ASCII whatever the model data contains.
        json.dump({"fetchedAt": int(time.time()), "items": items}, handle, ensure_ascii=True, indent=1)
        handle.write("\n")
    print(f"wrote {len(items)} models to {target.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
