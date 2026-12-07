"""Deploy ParkirVision pre-rendered static site to a free Hugging Face Static Space."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import HfApi


ROOT = Path(__file__).resolve().parents[2]
STATIC_SITE = ROOT / "deploy" / "static_site"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--space-name", default="parkirvision")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    if not (STATIC_SITE / "index.html").exists():
        raise SystemExit("Missing deploy/static_site/index.html — run deploy/static_export.py first.")

    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.space_name}"
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="static", private=args.private, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="hf_static_") as tmp:
        stage = Path(tmp) / "space"
        shutil.copytree(STATIC_SITE, stage)
        shutil.copy2(ROOT / "deploy" / "huggingface" / "README_static.md", stage / "README.md")
        print(f"Uploading Static Space to https://huggingface.co/spaces/{repo_id} ...", flush=True)
        api.upload_large_folder(
            repo_id=repo_id,
            repo_type="space",
            folder_path=str(stage),
        )

    slug = f"{user}-{args.space_name}".lower().replace("_", "-")
    print(f"Space page : https://huggingface.co/spaces/{repo_id}")
    print(f"Direct app : https://{slug}.hf.space/")


if __name__ == "__main__":
    main()
