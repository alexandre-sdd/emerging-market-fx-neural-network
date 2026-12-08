"""Download and hash the authors' pinned IRR releases for descriptive auditing."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"data/raw/regimes")
    args = parser.parse_args()
    spec = json.loads((ROOT/"config/regime_sources.json").read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir/"download_manifest.json"
    previous = json.loads(path.read_text()) if path.exists() else {"files": {}}
    files = {}
    for name, definition in spec["files"].items():
        target = args.output_dir/name
        old = previous["files"].get(name)
        if target.exists():
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if old is None or old["sha256"] != digest or old["url"] != definition["url"]:
                raise ValueError(f"Unverified existing source: {target}")
            files[name] = old
            print("Verified existing", name, flush=True)
            continue
        request = Request(definition["url"], headers={"User-Agent": "FX academic research dataset/1.0"})
        with urlopen(request, timeout=90) as response:
            body = response.read()
            content_type = response.headers.get("Content-Type")
            resolved_url = response.url
        signature = b"%PDF" if name.endswith(".pdf") else b"PK"
        if not body.startswith(signature):
            raise ValueError(f"Unexpected source content: {name}")
        target.write_bytes(body)
        files[name] = {**definition, "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                       "resolved_url": resolved_url, "content_type": content_type, "bytes": len(body),
                       "sha256": hashlib.sha256(body).hexdigest()}
        # Record each successful input so an interrupted download resumes safely.
        path.write_text(json.dumps({"schema_version": 1, "author_page": spec["author_page"],
                                    "citation": spec["citation"], "files": {**previous["files"], **files}}, indent=2)+"\n")
        print("Downloaded", name, len(body), "bytes", flush=True)


if __name__ == "__main__":
    main()
