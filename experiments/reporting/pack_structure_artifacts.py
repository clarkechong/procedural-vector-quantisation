"""Archive many raw streams/row arrays in <=64MiB bundles, preserving logical paths."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from experiments.structure.study import dump


def pack(root, limit=64*1024**2):
    if (root/"catalog.json").exists():
        saved = json.loads((root/"catalog.json").read_text())
        for archive in saved["archives"]:
            if hashlib.sha256((root/archive["path"]).read_bytes()).hexdigest() != archive["sha256"]:
                raise AssertionError("existing bundle checksum mismatch")
        # Resume safely if interrupted after catalog publication, before removing copies.
        for logical, archive in saved["files"].items():
            path = root/logical
            if path.is_file():
                with zipfile.ZipFile(root/archive) as handle:
                    if path.read_bytes() != handle.read(logical):
                        raise AssertionError("unarchived copy differs; preserving both")
                path.unlink()
        for path in sorted(root.glob("*")):
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()
        return dict(logical_files=len(saved["files"]), bundles=len(saved["archives"]),
                    bytes=sum(row["bytes"] for row in saved["archives"]))
    files = sorted(p for p in root.glob("*/*") if p.is_file())
    groups = {}
    for path in files:
        groups.setdefault(path.parent.name, []).append(path)
    index, archives = {}, []
    for group, entries in groups.items():
        batches, batch, size = [], [], 0
        for path in entries:
            n = path.stat().st_size
            if batch and size+n > limit-65536:
                batches.append(batch)
                batch, size = [], 0
            batch.append(path)
            size += n
        if batch:
            batches.append(batch)
        for part, batch in enumerate(batches, 1):
            archive = root/f"{group}-part{part:03d}.zip"
            expected = {}
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as handle:
                for path in batch:
                    name = path.relative_to(root).as_posix()
                    expected[name] = hashlib.sha256(path.read_bytes()).hexdigest()
                    handle.write(path, name)
                    index[name] = archive.name
            with zipfile.ZipFile(archive) as handle:
                for name, digest in expected.items():
                    if hashlib.sha256(handle.read(name)).hexdigest() != digest:
                        raise AssertionError(f"archive parity failed: {archive}/{name}")
            if archive.stat().st_size > limit:
                raise AssertionError("bundle exceeds predeclared 64MiB size")
            archives.append(dict(path=archive.name, entries=len(batch), bytes=archive.stat().st_size,
                                 sha256=hashlib.sha256(archive.read_bytes()).hexdigest()))
    # Publish the catalog only after all entries have passed byte-for-byte checks.
    dump(root/"catalog.json", dict(format="zip-store-v1", files=index, archives=archives,
        note="Research artifact packaging, not entropy coding. Codec ledger uses original extracted stream lengths, not ZIP lengths."))
    for path in files:
        path.unlink()
    for path in sorted(root.glob("*")):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    return dict(logical_files=len(files), bundles=len(archives), bytes=sum(row["bytes"] for row in archives))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {name: pack(args.out/name) for name in ("streams", "rows")}
    dump(args.out/"artifact-packaging.json", dict(status="PASS", roots=result, byte_identical=True, max_bundle_bytes=64*1024**2))
    print(json.dumps(result, indent=2))
