#!/usr/bin/env python3
"""
Run the one-shot LLM nutrition baseline against the labeler dataset.

From the menumatch repo root:

    source api/venv/bin/activate
    python tests/test-one-shot-llm.py \
      --openai-api-token "$OPENAI_API_KEY" \
      --menumatch-labeler-token "$MENUMATCH_LABELER_TOKEN" \
      --num-samples 5
"""

import argparse
import base64
import math
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests
from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, confloat


API_BASE_URL = "https://3vw53n9900.execute-api.us-east-1.amazonaws.com/dev"
HUSKYEATS_BASE_URL = "https://husky-eats.onrender.com/api"
PERCENT_MIN_GROUND_TRUTH = {
    "kcal": 100.0,
    "protein_g": 5.0,
    "carb_g": 5.0,
    "fat_g": 5.0,
}


class NutritionEstimate(BaseModel):
    kcal: confloat(ge=0.0, le=5000.0)
    protein_g: confloat(ge=0.0, le=500.0)
    carb_g: confloat(ge=0.0, le=1000.0)
    fat_g: confloat(ge=0.0, le=500.0)
    explanation: str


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
        description="Run a one-shot GPT nutrition benchmark using only the image."
    )
    parser.add_argument(
        "--openai-api-token",
        required=True,
        help="OpenAI API token for the one-shot nutrition estimator",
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
    parser.add_argument(
        "--model",
        default="gpt-5-mini",
        help="OpenAI model to use for the one-shot nutrition estimate (default: gpt-5-mini)",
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


def image_to_base64(pil_image: Image.Image) -> str:
    buffer = BytesIO()
    pil_image.save(buffer, format="JPEG")
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def total_ground_truth_nutrition(
    ground_truth: List[GroundTruthItem],
    nutrition_cache: Dict[str, Dict[str, float]],
) -> Dict[str, float]:
    totals = {
        "kcal": 0.0,
        "protein_g": 0.0,
        "carb_g": 0.0,
        "fat_g": 0.0,
    }
    for item in ground_truth:
        if item.id not in nutrition_cache:
            nutrition_cache[item.id] = get_nutrition_for_id(item.id)
        nutrition = nutrition_cache[item.id]
        totals["kcal"] += item.num_servings * nutrition["kcal"]
        totals["protein_g"] += item.num_servings * nutrition["protein_g"]
        totals["carb_g"] += item.num_servings * nutrition["carb_g"]
        totals["fat_g"] += item.num_servings * nutrition["fat_g"]
    return totals


def one_shot_nutrition_estimate(client: OpenAI, pil_image: Image.Image, model: str) -> Dict[str, Any]:
    prompt_text = (
        "You are a very rough nutrition estimator.\n\n"
        "You will be shown one image of a single dining hall plate.\n"
        "Estimate the TOTAL nutrition visible on the plate using only the image.\n\n"
        "Return your best guess for:\n"
        "- kcal\n"
        "- protein_g\n"
        "- carb_g\n"
        "- fat_g\n\n"
        "Rules:\n"
        "- Use only what is visually present on the plate.\n"
        "- Do not ask questions.\n"
        "- Do not mention uncertainty ranges.\n"
        "- Be conservative when unsure.\n"
        "- Output only the total plate nutrition, not per-item nutrition.\n"
        "- explanation should be 1-2 short sentences.\n"
    )

    response = client.responses.parse(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt_text},
                    {"type": "input_image", "image_url": image_to_base64(pil_image)},
                ],
            }
        ],
        text_format=NutritionEstimate,
    )

    return response.output_parsed.model_dump()


def compute_nutrition_metrics(
    results: List[Dict[str, Any]],
    macro_nutrients: Tuple[str, ...] = ("kcal", "protein_g", "carb_g", "fat_g"),
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}

    for name in macro_nutrients:
        abs_errors: List[float] = []
        sq_errors: List[float] = []
        perc_errors: List[float] = []

        for result in results:
            ground_truth_value = float(result["ground_truth_nutrition"][name])
            predicted_value = float(result["prediction"][name])
            error = predicted_value - ground_truth_value
            abs_error = abs(error)
            abs_errors.append(abs_error)
            sq_errors.append(error * error)
            if ground_truth_value >= PERCENT_MIN_GROUND_TRUTH[name]:
                perc_errors.append(abs_error / ground_truth_value)

        metrics[f"macro_mae_{name}"] = sum(abs_errors) / len(abs_errors) if abs_errors else 0.0
        metrics[f"macro_rmse_{name}"] = math.sqrt(sum(sq_errors) / len(sq_errors)) if sq_errors else 0.0
        metrics[f"macro_pmae_{name}"] = sum(perc_errors) / len(perc_errors) if perc_errors else 0.0

    return metrics


def format_metrics(metrics: Dict[str, float]) -> str:
    ordered_keys = [
        "macro_mae_kcal",
        "macro_rmse_kcal",
        "macro_pmae_kcal",
        "macro_mae_protein_g",
        "macro_rmse_protein_g",
        "macro_pmae_protein_g",
        "macro_mae_carb_g",
        "macro_rmse_carb_g",
        "macro_pmae_carb_g",
        "macro_mae_fat_g",
        "macro_rmse_fat_g",
        "macro_pmae_fat_g",
    ]
    lines = []
    for key in ordered_keys:
        if key in metrics:
            lines.append(f"{key:24} {metrics[key]:.4f}")
    return "\n".join(lines)


def run_benchmark(
    client: OpenAI,
    api_token: str,
    model: str,
    limit: int,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    nutrition_cache: Dict[str, Dict[str, float]] = {}

    for index, sample in enumerate(iter_samples(api_token, limit=limit), start=1):
        gt_nutrition = total_ground_truth_nutrition(sample.ground_truth, nutrition_cache)
        prediction = one_shot_nutrition_estimate(client, sample.image, model)

        print(
            f"[{index}/{limit}] Running {sample.object_key} "
            f"({sample.meal_time}, hall={sample.dining_hall_id}, date={sample.date})"
        )
        print(f"  GT nutrition: {gt_nutrition}")
        print(
            "  Pred nutrition: "
            f"{{'kcal': {prediction['kcal']}, 'protein_g': {prediction['protein_g']}, "
            f"'carb_g': {prediction['carb_g']}, 'fat_g': {prediction['fat_g']}}}"
        )
        print(f"  Explanation: {prediction['explanation']}")

        results.append(
            {
                "object_key": sample.object_key,
                "difficulty": sample.difficulty,
                "ground_truth_nutrition": gt_nutrition,
                "prediction": prediction,
            }
        )

    return results


def main() -> int:
    args = parse_args()
    if args.num_samples < 1:
        raise ValueError("--num-samples must be at least 1")

    client = OpenAI(api_key=args.openai_api_token)
    results = run_benchmark(
        client=client,
        api_token=args.menumatch_labeler_token,
        model=args.model,
        limit=args.num_samples,
    )
    metrics = compute_nutrition_metrics(results)

    print("\nMetrics")
    print(format_metrics(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
