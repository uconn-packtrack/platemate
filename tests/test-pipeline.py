#!/usr/bin/env python3
"""
Run the full MenuMatch pipeline against the labeler dataset.

From the menumatch repo root:

    source api/venv/bin/activate
    python tests/test-pipeline.py \
      --openai-api-token "$OPENAI_API_KEY" \
      --menumatch-labeler-token "$MENUMATCH_LABELER_TOKEN" \
      --num-samples 5
"""

import argparse
import math
import os
import sys
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests
from PIL import Image


API_BASE_URL = "https://3vw53n9900.execute-api.us-east-1.amazonaws.com/dev"
HUSKYEATS_BASE_URL = "https://husky-eats.onrender.com/api"
REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class GroundTruthItem:
    id: str
    num_servings: float


@dataclass
class Sample:
    object_key: str
    image: Image.Image
    dining_hall_id: str
    meal_time: str
    date: str
    difficulty: Optional[str]
    ground_truth: List[GroundTruthItem]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the MenuMatch pipeline against the labeler dataset and report notebook metrics."
    )
    parser.add_argument(
        "--openai-api-token",
        required=True,
        help="OpenAI API token used by api/app/pipeline.py",
    )
    parser.add_argument(
        "--menumatch-labeler-token",
        required=True,
        help="API token for the MenuMatch labeler dataset endpoints",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="Number of dataset samples to evaluate (default: 1)",
    )
    return parser.parse_args()


def auth_headers(api_token: str) -> Dict[str, str]:
    return {"X-Api-Key": api_token}


def fetch_dataset_metadata(api_token: str) -> List[Dict[str, Any]]:
    response = requests.get(f"{API_BASE_URL}/dataset", headers=auth_headers(api_token), timeout=60)
    response.raise_for_status()
    data = response.json()
    return data.get("items", data)


def get_download_url(api_token: str, object_key: str, bucket: Optional[str] = None) -> str:
    payload: Dict[str, Any] = {"objectKey": object_key}
    if bucket:
        payload["bucket"] = bucket

    response = requests.post(
        f"{API_BASE_URL}/downloads/presign",
        headers=auth_headers(api_token),
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["downloadUrl"]


def load_image(api_token: str, object_key: str, bucket: Optional[str] = None) -> Image.Image:
    download_url = get_download_url(api_token, object_key, bucket=bucket)
    response = requests.get(download_url, timeout=120)
    response.raise_for_status()
    return Image.open(BytesIO(response.content)).convert("RGB")


def get_nutrition_for_id(menu_item_id: str) -> Dict[str, float]:
    response = requests.get(f"{HUSKYEATS_BASE_URL}/menuitem/{menu_item_id}", timeout=60)
    response.raise_for_status()
    data = response.json()
    return {
        "kcal": float(data["calories"]),
        "protein_g": float(data["protein_g"]),
        "carb_g": float(data["totalcarbohydrate_g"]),
        "fat_g": float(data["totalfat_g"]),
    }


def iter_samples(api_token: str, limit: Optional[int] = None) -> Iterable[Sample]:
    metadata_items = fetch_dataset_metadata(api_token)
    if limit is not None:
        metadata_items = metadata_items[:limit]

    for meta in metadata_items:
        object_key = meta["objectKey"]
        bucket = meta.get("bucket")

        yield Sample(
            object_key=object_key,
            image=load_image(api_token, object_key, bucket=bucket),
            dining_hall_id=str(meta.get("diningHallId")),
            meal_time=str(meta.get("mealtime")),
            date=str(meta.get("mealDate")),
            difficulty=meta.get("difficulty"),
            ground_truth=[
                GroundTruthItem(
                    id=str(item["menuItemId"]),
                    num_servings=float(item["servings"]),
                )
                for item in meta.get("items", [])
            ],
        )


def _items_to_dict(items: Iterable[Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for item in items:
        if hasattr(item, "id"):
            item_id = str(item.id)
            servings = float(item.num_servings)
        else:
            item_id = str(item["id"])
            servings = float(item.get("num_servings", 0.0))
        out[item_id] = servings
    return out


def compute_all_metrics(
    results: List[Dict[str, Any]],
    get_nutrition_for_id_fn=None,
    macro_nutrients: Tuple[str, ...] = ("kcal", "protein_g", "carb_g", "fat_g"),
) -> Dict[str, float]:
    tp = fp = fn = 0
    jaccards: List[float] = []
    exact_match_count = 0

    abs_errors: List[float] = []
    sq_errors: List[float] = []
    perc_errors: List[float] = []

    for result in results:
        gt = _items_to_dict(result["ground_truth"])
        pred = _items_to_dict(result["predictions"])

        gt_ids = {item_id for item_id, servings in gt.items() if servings > 0}
        pred_ids = {item_id for item_id, servings in pred.items() if servings > 0}

        intersection = gt_ids & pred_ids
        tp += len(intersection)
        fp += len(pred_ids - gt_ids)
        fn += len(gt_ids - pred_ids)

        union = gt_ids | pred_ids
        jaccards.append(len(intersection) / len(union) if union else 1.0)

        if gt_ids == pred_ids:
            exact_match_count += 1

        for item_id in set(gt) | set(pred):
            ground_truth_servings = gt.get(item_id, 0.0)
            predicted_servings = pred.get(item_id, 0.0)
            error = predicted_servings - ground_truth_servings
            abs_error = abs(error)
            abs_errors.append(abs_error)
            sq_errors.append(error * error)
            if ground_truth_servings > 0:
                perc_errors.append(abs_error / ground_truth_servings)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    metrics: Dict[str, float] = {
        "cls_precision": precision,
        "cls_recall": recall,
        "cls_f1": f1,
        "cls_avg_jaccard": sum(jaccards) / len(jaccards) if jaccards else 0.0,
        "cls_exact_match": exact_match_count / len(results) if results else 0.0,
        "portion_mae_servings": sum(abs_errors) / len(abs_errors) if abs_errors else 0.0,
        "portion_rmse_servings": math.sqrt(sum(sq_errors) / len(sq_errors)) if sq_errors else 0.0,
        "portion_pmae_servings": sum(perc_errors) / len(perc_errors) if perc_errors else 0.0,
    }

    if get_nutrition_for_id_fn is None:
        return metrics

    nutrition_cache: Dict[str, Dict[str, float]] = {}

    def nutrition(item_id: str) -> Dict[str, float]:
        if item_id not in nutrition_cache:
            nutrition_cache[item_id] = get_nutrition_for_id_fn(item_id)
        return nutrition_cache[item_id]

    macro_abs_errors = {name: [] for name in macro_nutrients}
    macro_perc_errors = {name: [] for name in macro_nutrients}

    for result in results:
        gt = _items_to_dict(result["ground_truth"])
        pred = _items_to_dict(result["predictions"])

        gt_totals = {name: 0.0 for name in macro_nutrients}
        pred_totals = {name: 0.0 for name in macro_nutrients}

        for item_id, servings in gt.items():
            info = nutrition(item_id)
            for name in macro_nutrients:
                gt_totals[name] += servings * float(info[name])

        for item_id, servings in pred.items():
            info = nutrition(item_id)
            for name in macro_nutrients:
                pred_totals[name] += servings * float(info[name])

        for name in macro_nutrients:
            abs_error = abs(pred_totals[name] - gt_totals[name])
            macro_abs_errors[name].append(abs_error)
            if gt_totals[name] > 0:
                macro_perc_errors[name].append(abs_error / gt_totals[name])

    for name in macro_nutrients:
        abs_list = macro_abs_errors[name]
        perc_list = macro_perc_errors[name]
        metrics[f"macro_mae_{name}"] = sum(abs_list) / len(abs_list) if abs_list else 0.0
        metrics[f"macro_pmae_{name}"] = sum(perc_list) / len(perc_list) if perc_list else 0.0

    return metrics


def run_model_on_dataset(predict_fn, api_token: str, limit: int) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    for index, sample in enumerate(iter_samples(api_token, limit=limit), start=1):
        print(
            f"[{index}/{limit}] Running {sample.object_key} "
            f"({sample.meal_time}, hall={sample.dining_hall_id}, date={sample.date})"
        )
        predictions = predict_fn(
            sample.image,
            sample.dining_hall_id,
            sample.meal_time,
            sample.date,
        )
        print(f"  GT: {sample.ground_truth}")
        print(f"  Pred: {predictions}")
        results.append(
            {
                "object_key": sample.object_key,
                "dining_hall_id": sample.dining_hall_id,
                "meal_time": sample.meal_time,
                "date": sample.date,
                "difficulty": sample.difficulty,
                "ground_truth": sample.ground_truth,
                "predictions": predictions,
            }
        )

    return results


def format_metrics(metrics: Dict[str, float]) -> str:
    ordered_keys = [
        "cls_precision",
        "cls_recall",
        "cls_f1",
        "cls_avg_jaccard",
        "cls_exact_match",
        "portion_mae_servings",
        "portion_rmse_servings",
        "portion_pmae_servings",
        "macro_mae_kcal",
        "macro_pmae_kcal",
        "macro_mae_protein_g",
        "macro_pmae_protein_g",
        "macro_mae_carb_g",
        "macro_pmae_carb_g",
        "macro_mae_fat_g",
        "macro_pmae_fat_g",
    ]
    lines = []
    for key in ordered_keys:
        if key in metrics:
            lines.append(f"{key:24} {metrics[key]:.4f}")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    if args.num_samples < 1:
        raise ValueError("--num-samples must be at least 1")

    sys.path.insert(0, str(REPO_ROOT))
    os.environ["OPENAI_API_KEY"] = args.openai_api_token

    from api.app.pipeline import predict

    results = run_model_on_dataset(
        predict_fn=predict,
        api_token=args.menumatch_labeler_token,
        limit=args.num_samples,
    )
    metrics = compute_all_metrics(results, get_nutrition_for_id_fn=get_nutrition_for_id)

    print("\nMetrics")
    print(format_metrics(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
