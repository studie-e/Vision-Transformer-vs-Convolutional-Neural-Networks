"""Recreate the source fingerprint recorded by src.train.environment from Git history."""
import csv
import hashlib
import io
import json
from pathlib import Path, PureWindowsPath
import re
import subprocess
from zipfile import ZipFile


def fingerprints(commit):
    if not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("Expected a full Git commit ID")
    archive = subprocess.check_output(["git", "archive", "--format=zip", commit, "src"])
    with ZipFile(io.BytesIO(archive)) as z:
        paths = sorted((p for p in z.namelist() if p.endswith(".py")), key=PureWindowsPath)
        contents = {p: z.read(p).replace(b"\r\n", b"\n") for p in paths}
    # The original fingerprint includes line endings. Six runs used a mixed checkout.
    for convention in ("LF", "CRLF", "CRLF except LF in src/models/swin.py"):
        digest = hashlib.sha256()
        for path, data in contents.items():
            if convention == "CRLF" or (convention.startswith("CRLF except") and path != "src/models/swin.py"):
                data = data.replace(b"\n", b"\r\n")
            digest.update(path.encode())
            digest.update(data)
        yield digest.hexdigest(), convention


def main():
    paths = subprocess.check_output(["git", "ls-files", "runs/"], text=True).splitlines()
    files = sorted(Path(p) for p in paths if p.endswith("/metadata.json"))
    if len(files) != 69:
        raise ValueError(f"Expected 69 tracked runs, found {len(files)}")
    cache, rows = {}, []
    for path in files:
        meta = json.loads(path.read_text(encoding="utf-8"))
        commit, digest = meta["commit"], meta["source_sha256"]
        if commit not in cache:
            cache[commit] = dict(fingerprints(commit))
        if digest not in cache[commit]:
            raise ValueError(f"{path}: source mismatch at {commit}")
        rows.append(dict(run=path.parent.as_posix(), commit=commit,
                         git_status_nonempty=int(bool(meta["git_status"].strip())),
                         line_endings=cache[commit][digest], source_sha256=digest))
    with Path("reports/run_sources.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} runs at {len(cache)} commits, "
          f"{sum(r['git_status_nonempty'] for r in rows)} with local changes")


if __name__ == "__main__":
    main()
