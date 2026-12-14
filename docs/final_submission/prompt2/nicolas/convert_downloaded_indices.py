"""Stage converted official workbooks using the repository's normal parser."""
import hashlib
import json
from datetime import datetime, timezone

from fx_forecasting.config import RAW_DIR
from fx_forecasting.data.external_indices import (
    EXTERNAL_MANIFEST,
    convert_index_file,
    index_csv_path,
    index_sources,
)

manifest = {}
for name, source in index_sources().items():
    path = RAW_DIR / name / source["file"]
    series = convert_index_file(name, path, source)
    assert series.index.is_unique
    assert series.gt(0).all()
    csv_path = index_csv_path(name)
    series.rename_axis("month").to_csv(csv_path)
    manifest[name] = {
        "url": source["url"],
        "file": source["file"],
        "retrieved_file_mtime_utc": datetime.fromtimestamp(
            path.stat().st_mtime, timezone.utc
        ).isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "converted_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "first": str(series.index.min()),
        "last": str(series.index.max()),
        "months": int(series.size),
        "missing_calendar_months": int(series.index.max().ordinal - series.index.min().ordinal + 1 - series.size),
    }
EXTERNAL_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
print(EXTERNAL_MANIFEST.read_text(), end="")
