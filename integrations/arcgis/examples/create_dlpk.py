"""Create a Delineate Anything v2 ArcGIS Deep Learning Package."""

import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
EMD_FILE = PROJECT_DIR / "DelineateAnythingv2.emd"
ARCHIVE_FILE = PROJECT_DIR / "DelineateAnythingv2.dlpk"
ZIP_FILE = PROJECT_DIR / "DelineateAnythingv2.zip"


def download_model(model_file: Path, model_url: str) -> None:
    model_file.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{model_file.name}.",
        suffix=".download",
        dir=model_file.parent,
    )
    os.close(file_descriptor)
    temporary_file = Path(temporary_name)

    try:
        request = urllib.request.Request(
            model_url,
            headers={"User-Agent": "DelineateAnything-ArcGIS-DLPK-Builder"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            with temporary_file.open("wb") as output:
                shutil.copyfileobj(response, output)

        if temporary_file.stat().st_size == 0:
            raise RuntimeError("The downloaded model file is empty")

        temporary_file.replace(model_file)
        print(f"Downloaded model: {model_file}")
    finally:
        temporary_file.unlink(missing_ok=True)


def package_files(model_file: Path) -> list[Path]:
    files = [
        EMD_FILE,
        PROJECT_DIR / "README.md",
        *sorted(PROJECT_DIR.glob("*.py")),
        *sorted(PROJECT_DIR.glob("*.json")),
        model_file,
    ]
    missing = [path for path in files if not path.is_file()]
    if missing:
        names = ", ".join(str(path.relative_to(PROJECT_DIR)) for path in missing)
        raise FileNotFoundError(f"Required package file(s) missing: {names}")
    return files


def create_dlpk() -> Path:
    with EMD_FILE.open("r", encoding="utf-8") as emd_stream:
        model_definition = json.load(emd_stream)

    model_file = PROJECT_DIR / model_definition["ModelFile"]
    if not model_file.is_file():
        model_url = model_definition["ModelDownloadUrl"]
        download_model(model_file, model_url)
    else:
        print(f"Using existing model: {model_file}")

    ZIP_FILE.unlink(missing_ok=True)
    files = package_files(model_file)
    with zipfile.ZipFile(ZIP_FILE, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for source in files:
            archive.write(source, source.relative_to(PROJECT_DIR).as_posix())

    ARCHIVE_FILE.unlink(missing_ok=True)
    ZIP_FILE.replace(ARCHIVE_FILE)
    print(f"Created package: {ARCHIVE_FILE}")
    return ARCHIVE_FILE


if __name__ == "__main__":
    create_dlpk()
