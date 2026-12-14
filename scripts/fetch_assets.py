"""Install the exact FSDS runtime and detector checkpoint used in the reference runs."""

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
ASSETS = json.loads((ROOT / "configs/assets.json").read_text(encoding="utf-8"))


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def fetch(path, asset):
    if path.is_file():
        verify(path, asset["sha256"])
        print(f"Verified {path.relative_to(ROOT)}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.part")
    print(f"Downloading {path.name}", flush=True)
    try:
        request = Request(asset["url"], headers={"User-Agent": "FSAI-NTU-reproduction"})
        with urlopen(request, timeout=90) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        verify(temporary, asset["sha256"])
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    runtime = ROOT / "runs/fsds_runtime"
    fsds = ASSETS["fsds"]
    if runtime.exists():
        for name, digest in fsds["files"].items():
            verify(runtime / name, digest)
    else:
        archive = ROOT / "runs/downloads/fsds-v2.2.0-windows.zip"
        fetch(archive, fsds)
        with TemporaryDirectory(dir=runtime.parent) as temporary:
            extracted = Path(temporary) / "fsds_runtime"
            with ZipFile(archive) as package:
                package.extractall(extracted)
            for name, digest in fsds["files"].items():
                verify(extracted / name, digest)
            extracted.rename(runtime)
    print("Verified FSDS executable and shader package", flush=True)
    fetch(ROOT / "runs/external_weights/zawar_fsoco_yolov8m.pt", ASSETS["weights"])


if __name__ == "__main__":
    main()
