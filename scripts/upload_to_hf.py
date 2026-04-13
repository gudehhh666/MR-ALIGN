"""Upload MR-ALIGN training data to HuggingFace Hub.

Usage:
    python scripts/upload_to_hf.py \
        --repo_id your-org/mr-align-data \
        --data_dir /path/to/local/data \
        --token $HF_TOKEN
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo

DATA_FILES = [
    "all_training_data.json",
    "all_training_data_refine.json",
    "seg.txt",
    "global_space.jsonl",
    "nq_open_train/thinking_true_no_thinking_false_annotation_convert_good.json",
    "nq_open_train/thinking_true_no_thinking_false_annotation_convert_bad.json",
    "nq_open_train/thinking_false_no_thinking_true_annotation_convert.json",
    "nq_open_train/uncertain_annotation_convert.json",
    "sciq_train/thinking_true_no_thinking_false_annotation_convert_good.json",
    "sciq_train/thinking_true_no_thinking_false_annotation_convert_bad.json",
    "sciq_train/thinking_false_no_thinking_true_annotation_convert.json",
    "sciq_train/uncertain_annotation_convert.json",
]


def main():
    parser = argparse.ArgumentParser(description="Upload MR-ALIGN data to HuggingFace")
    parser.add_argument("--repo_id", required=True, help="HuggingFace repo (e.g., your-org/mr-align-data)")
    parser.add_argument("--data_dir", required=True, help="Local data directory")
    parser.add_argument("--token", default=None, help="HuggingFace token (or set HF_TOKEN env)")
    parser.add_argument("--private", action="store_true", help="Create private repo")
    args = parser.parse_args()

    token = args.token or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)

    create_repo(args.repo_id, repo_type="dataset", private=args.private, exist_ok=True, token=token)

    data_dir = Path(args.data_dir)
    for rel_path in DATA_FILES:
        local_path = data_dir / rel_path
        if local_path.exists():
            print(f"Uploading {rel_path} ({local_path.stat().st_size / 1e6:.1f} MB)...")
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=rel_path,
                repo_id=args.repo_id,
                repo_type="dataset",
            )
        else:
            print(f"Skipping {rel_path} (not found at {local_path})")

    print(f"\nDone! Dataset: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
