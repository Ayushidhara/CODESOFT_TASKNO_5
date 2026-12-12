"""Download the OpenCV Zoo YuNet and SFace ONNX models into assets/models."""

from __future__ import annotations

import shutil
import tempfile
import urllib.request
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "assets" / "models"
MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/"
        "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        232_589,
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/"
        "models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        38_696_353,
    ),
}


def download_models() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename, (url, minimum_size) in MODELS.items():
        destination = MODEL_DIR / filename
        if destination.is_file() and destination.stat().st_size == minimum_size:
            print(f"Already present: {destination}")
            continue

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f"{filename}.",
                suffix=".download",
                dir=MODEL_DIR,
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                request = urllib.request.Request(
                    url,
                    headers={"User-Agent": "FaceLab-local-setup"},
                )
                with urllib.request.urlopen(request, timeout=60) as response:
                    shutil.copyfileobj(response, temporary_file)
            if temporary_path.stat().st_size != minimum_size:
                raise RuntimeError(
                    f"Downloaded {filename} has an unexpected size "
                    f"({temporary_path.stat().st_size} bytes)."
                )
            temporary_path.replace(destination)
            print(f"Downloaded: {destination}")
        except Exception as error:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Could not download {filename}. Check the internet connection "
                f"and retry. Source: {url}"
            ) from error


if __name__ == "__main__":
    download_models()
