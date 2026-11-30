"""Transparent research-artifact archives; codec rates always use extracted bytes."""

from functools import lru_cache
import json
from pathlib import Path
import zipfile


@lru_cache(maxsize=8)
def catalog(path):
    return json.loads(Path(path).read_text())["files"]


@lru_cache(maxsize=16)
def archive_handle(path):
    return zipfile.ZipFile(path)


def read_stream(path):
    path = Path(path)
    if path.is_file():
        return path.read_bytes()
    for base in path.parents:
        index = base/"catalog.json"
        if index.is_file():
            logical = path.relative_to(base).as_posix()
            archive = catalog(str(index)).get(logical)
            if archive is not None:
                return archive_handle(str(base/archive)).read(logical)
    raise FileNotFoundError(path)
