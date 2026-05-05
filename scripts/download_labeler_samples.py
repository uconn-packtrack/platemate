#!/usr/bin/env python3
"""
Download MenuMatch Labeler dataset images for local inspection.

From the menumatch repo root:

    source api/venv/bin/activate
    python scripts/download_labeler_samples.py "$MENUMATCH_LABELER_TOKEN"
"""

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


API_BASE_URL = "https://3vw53n9900.execute-api.us-east-1.amazonaws.com/dev"
REPO_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = REPO_ROOT / "samples"
REQUEST_INTERVAL_SECONDS = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download all MenuMatch labeler dataset images into ./samples. "
            "The only required input is your MenuMatch labeler API key."
        )
    )
    parser.add_argument("api_key", help="MenuMatch labeler API key")
    return parser.parse_args()


def auth_headers(api_key: str) -> Dict[str, str]:
    return {"X-Api-Key": api_key}


def fetch_dataset_metadata(api_key: str) -> List[Dict[str, Any]]:
    response = requests.get(
        f"{API_BASE_URL}/dataset",
        headers=auth_headers(api_key),
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    items = data.get("items", data)
    if not isinstance(items, list):
        raise ValueError("Unexpected dataset metadata response shape")
    return items


def get_download_url(api_key: str, object_key: str, bucket: Optional[str] = None) -> str:
    payload: Dict[str, Any] = {"objectKey": object_key}
    if bucket:
        payload["bucket"] = bucket

    response = requests.post(
        f"{API_BASE_URL}/downloads/presign",
        headers=auth_headers(api_key),
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["downloadUrl"]


def output_path_for_meta(meta: Dict[str, Any]) -> Path:
    object_key = str(meta["objectKey"])
    object_path = Path(object_key)
    suffix = object_path.suffix or ".jpg"

    sample_id = meta.get("id")
    if sample_id is None or str(sample_id).strip() == "":
        sample_id = object_path.stem

    return OUTPUT_DIR / f"{sample_id}{suffix}"


def download_image(api_key: str, meta: Dict[str, Any]) -> Path:
    object_key = str(meta["objectKey"])
    bucket = meta.get("bucket")
    output_path = output_path_for_meta(meta)

    download_url = get_download_url(api_key, object_key, bucket=bucket)
    response = requests.get(download_url, timeout=120)
    response.raise_for_status()
    output_path.write_bytes(response.content)
    return output_path


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata_items = fetch_dataset_metadata(args.api_key)
    total = len(metadata_items)
    print(f"Found {total} dataset images. Downloading to {OUTPUT_DIR} ...")

    last_started_at = 0.0
    for index, meta in enumerate(metadata_items, start=1):
        elapsed = time.monotonic() - last_started_at
        if last_started_at and elapsed < REQUEST_INTERVAL_SECONDS:
            time.sleep(REQUEST_INTERVAL_SECONDS - elapsed)

        last_started_at = time.monotonic()
        output_path = download_image(args.api_key, meta)
        print(f"[{index}/{total}] Saved {output_path.name}")

    print("Done.")


if __name__ == "__main__":
    main()
