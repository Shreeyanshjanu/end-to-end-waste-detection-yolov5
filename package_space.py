"""Build an allowlisted Space archive without copying datasets, logs or local secrets."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
FILES = (
    "README.md", "LICENSE", "Dockerfile", ".dockerignore", ".streamlit/config.toml",
    "app.py", "config.json", "requirements.txt", "models/best.pt",
    "examples/drinkcan.png", "examples/foodcan.png", "docs/scanner.png",
    "wasteDetection/__init__.py", "wasteDetection/inference.py", "wasteDetection/detector.py",
    "tests/test_scanner.py", "package_space.py",
)


def build():
    files = list(FILES)
    if (ROOT / "models/waste.onnx").is_file():
        files.append("models/waste.onnx")
    target = ROOT / "Smart-Waste-Space.zip"
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(ROOT / name, name)
    print(f"{target} ({len(files)} files)")


if __name__ == "__main__":
    build()
