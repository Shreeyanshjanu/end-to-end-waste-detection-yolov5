"""Build an allowlisted Space archive without copying datasets, logs or local secrets."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
COMMON = (
    "LICENSE", "config.json", "requirements-inference.txt", "models/best.pt",
    "examples/drinkcan.png", "examples/foodcan.png",
    "wasteDetection/__init__.py", "wasteDetection/inference.py", "wasteDetection/detector.py",
)
STREAMLIT = (
    "README.md", "Dockerfile", ".dockerignore", ".streamlit/config.toml",
    "app.py", "requirements.txt", "docs/scanner.png", "tests/test_scanner.py", "package_space.py",
    "README-gradio.md",
)
GRADIO = ("gradio_app.py", "tests/test_gradio.py", "tests/test_scanner.py")


def build(sdk="streamlit"):
    gradio = sdk == "gradio"
    files = [*COMMON, *(GRADIO if gradio else STREAMLIT)]
    if (ROOT / "models/waste.onnx").is_file():
        files.append("models/waste.onnx")
    target = ROOT / ("Smart-Waste-Gradio.zip" if gradio else "Smart-Waste-Space.zip")
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(ROOT / name, name)
        if gradio:
            archive.write(ROOT / "README-gradio.md", "README.md")
            archive.write(ROOT / "requirements-gradio.txt", "requirements.txt")
        print(f"{target} ({len(archive.namelist())} files)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", choices=("streamlit", "gradio"), default="streamlit")
    build(parser.parse_args().sdk)
