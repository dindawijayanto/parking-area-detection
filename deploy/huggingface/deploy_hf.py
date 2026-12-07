"""Deploy ParkirVision to a Hugging Face Docker Space without modifying local repo README.md."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import HfApi


ROOT = Path(__file__).resolve().parents[2]


def copy_runtime_tree(stage: Path) -> None:
    for rel in ("Dockerfile", ".dockerignore", "app", "src", "data/annotations", "data/raw/frames", "data/raw/orig_full"):
        src = ROOT / rel
        dst = stage / rel
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    for rel in (
        "data/raw/raw_05-11-2026_afternoon_top_Dinda.mp4",
        "data/raw/raw_09-11-2026_morning_top_Dinda.mp4",
        "results/pcd_eval/best_config.json",
        "results/v4_tuned_fullframe/v4_tuned_xgb.joblib",
        "results/dinda_vs_ours/v1_dinda_xgb.joblib",
        "results/dinda_vs_ours/v1_dinda_rf.joblib",
    ):
        src = ROOT / rel
        if src.exists():
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    for rel in ("results/dl_kaggle", "results/stage2_hybrid"):
        shutil.copytree(ROOT / rel, stage / rel, dirs_exist_ok=True)

    # Unwarped original photographs used by Video Asli mode
    ds_root = ROOT / "masking-parkir" / "public" / "dataset"
    if ds_root.exists():
        for img in ds_root.rglob("*_full.jpg"):
            rel = img.relative_to(ROOT)
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, dst)

    # Portable ONNX location inside Docker container
    yolo_dst = stage / "models" / "yolo11n-seg.onnx"
    yolo_dst.parent.mkdir(parents=True, exist_ok=True)
    yolo_repo = ROOT / "models" / "yolo11n-seg.onnx"
    yolo_local = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "MaskingParkir" / "models" / "yolo11n-seg.onnx"
    yolo_src = yolo_repo if yolo_repo.exists() else yolo_local
    if yolo_src.exists():
        shutil.copy2(yolo_src, yolo_dst)

    req_dst = stage / "deploy" / "huggingface" / "requirements-docker.txt"
    req_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "deploy" / "huggingface" / "requirements-docker.txt", req_dst)
    shutil.copy2(ROOT / "deploy" / "huggingface" / "README.md", stage / "README.md")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--space-name", default="parkirvision")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.space_name}"
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="hf_parkir_") as tmp:
        stage = Path(tmp) / "space"
        stage.mkdir(parents=True, exist_ok=True)
        print(f"Staging Hugging Face Space bundle in {stage}...")
        copy_runtime_tree(stage)
        print(f"Uploading Space to https://huggingface.co/spaces/{repo_id} ...")
        api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=str(stage))
    print(f"Deployed! Live Space URL: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
