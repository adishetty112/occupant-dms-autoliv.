#!/usr/bin/env python3
"""Download the FaceAttribNet ONNX weights used for sunglasses detection.

The model is intentionally not committed to Git because it is ~43 MB.
Run from the repository root:
    python tools/download_face_attribute_model.py
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "face_attrib_net.onnx"
MODEL_URL = (
    "https://github.com/yakhyo/face-attribute/releases/download/"
    "weights/face_attrib_net.onnx"
)
EXPECTED_SHA256 = "1bf7c6453bec2fb28e0830f3a76dceb9ffd020124f87b28da5355940a7bc6e48"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.is_file():
        actual = sha256_file(MODEL_PATH)
        if actual == EXPECTED_SHA256:
            print(f"[OK] Model already verified: {MODEL_PATH}")
            return 0
        print("[INFO] Existing model is not the expected file; downloading a clean copy.")

    temporary = MODEL_PATH.with_suffix(".onnx.download")
    request = urllib.request.Request(
        MODEL_URL,
        headers={"User-Agent": "occupant-dms-model-setup/1.0"},
    )
    try:
        print("[INFO] Downloading FaceAttribNet ONNX weights (~43 MB)...")
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
            total = int(response.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total:
                    print(f"  {downloaded * 100 // total:3d}% ({downloaded:,}/{total:,} bytes)", end="\r")
        print()
        actual = sha256_file(temporary)
        if actual != EXPECTED_SHA256:
            raise RuntimeError(
                "SHA-256 verification failed. "
                f"Expected {EXPECTED_SHA256}, received {actual}."
            )
        temporary.replace(MODEL_PATH)
        print(f"[OK] Model downloaded and verified: {MODEL_PATH}")
        return 0
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        print(f"[ERROR] Model download failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
