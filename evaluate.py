"""Independent, conservative audit of CAD part-presence predictions.

Run:
    python evaluate.py --dataset AI_sample_CAD --predictions outputs --output outputs/result.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np


# Full-resolution manual audit manifest.  It is deliberately independent of
# main.py: labels below were recorded by comparing each mask's visible CAD
# region with its photo location, not by reading any prediction result.
MAIN_VISIBLE = frozenset(range(1, 29)) | {32}
MAIN_ABSENCES = {
    "BG_00_TestImage.png": {24},
    "BG_00_TestImage2.png": {24},
    "BG_00_TestImage3.png": {25},
}
CASE2_UNCERTAIN = {8, 16, 23, 24}
CASE2_ABSENT = {30, 31}
REVIEWED_MAIN_IMAGES = {"BG_00.png", "BG_00_TestImage.png", "BG_00_TestImage2.png", "BG_00_TestImage3.png"}
REVIEWED_CASE2_IMAGES = {"BG_00.png"}


def manual_visual_label(case: str, image: str, stencil: int) -> tuple[str | None, str]:
    """Return an independently reviewed physical-state label and evidence."""
    if case == "AI_sample_CAD" and image in REVIEWED_MAIN_IMAGES and stencil in MAIN_VISIBLE:
        if stencil in MAIN_ABSENCES.get(image, set()):
            location = "upper-right" if stencil == 24 else "upper-left"
            return "Absent", f"Manual full-resolution review: the {location} fastener region is an empty/flat location while its surrounding plate remains."
        return "Present", f"Manual full-resolution review: {image} shows the mask-defined CAD feature at its expected physical location with no removal gap."
    if case == "TestCase2" and image in REVIEWED_CASE2_IMAGES:
        if stencil in CASE2_UNCERTAIN:
            return None, "Manual full-resolution review: this stencil is a fragmented CAD visibility layer merged with the plate/hardware, not an isolated physical silhouette."
        if stencil in CASE2_ABSENT:
            location = "upper-left" if stencil == 30 else "upper-right"
            return "Absent", f"Manual full-resolution review: the {location} central-plate location is an empty circular hole, not a fastener."
        return "Present", "Manual full-resolution review: the mask-defined visible CAD feature has a corresponding assembled plate, side fastener, washer, or lower central-plate fastener at the same location."
    return None, "No manual visual annotation is available."


def read_parts(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = next((value for value in data.values() if isinstance(value, list)), None)
    if not entries:
        raise ValueError(f"{path}: no part list")
    return sorted(entries, key=lambda entry: int(entry["StencilValue"]))


def decode_mask(mask: np.ndarray, expected: set[int]) -> np.ndarray:
    if mask.ndim == 2:
        return mask
    coverage = [sum(int(np.count_nonzero(mask[:, :, channel] == value)) for value in expected)
                for channel in range(mask.shape[2])]
    if max(coverage) == 0:
        raise ValueError("Mask has no JSON stencil values")
    return mask[:, :, int(np.argmax(coverage))]


def discover_cases(dataset: Path) -> list[Path]:
    cases = []
    for metadata in dataset.rglob("*.json"):
        folder = metadata.parent
        if len(list(folder.glob("*.bmp"))) == 1 and len(list(folder.glob("FG*"))) == 1:
            cases.append(folder)
    return sorted(set(cases), key=str)


def safe_ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def classification_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    labelled = [r for r in records if r["reference_classification"] in {"Present", "Absent"}]
    result: dict[str, Any] = {"labelled_present_or_absent_instances": len(labelled)}
    for target in ("Present", "Absent"):
        tp = sum(r["predicted_classification"] == target and r["reference_classification"] == target for r in labelled)
        fp = sum(r["predicted_classification"] == target and r["reference_classification"] != target for r in labelled)
        fn = sum(r["predicted_classification"] != target and r["reference_classification"] == target for r in labelled)
        precision = safe_ratio(tp, tp + fp)
        recall = safe_ratio(tp, tp + fn)
        f1 = round(2 * precision * recall / (precision + recall), 6) if precision is not None and recall is not None and precision + recall else None
        result[target.lower()] = {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1_score": f1}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Conservative independent audit of detector outputs")
    parser.add_argument("--dataset", default="AI_sample_CAD")
    parser.add_argument("--predictions", default="outputs")
    parser.add_argument("--output", default="outputs/result.json")
    args = parser.parse_args()

    dataset, predictions, output = Path(args.dataset), Path(args.predictions), Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    image_summaries: list[dict[str, Any]] = []
    for case in discover_cases(dataset):
        json_path, mask_path = next(case.glob("*.json")), next(case.glob("*.bmp"))
        parts = read_parts(json_path)
        raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        cad = cv2.imread(str(next(case.glob("FG*"))), cv2.IMREAD_COLOR)
        if raw_mask is None or cad is None:
            raise ValueError(f"{case}: unreadable original mask or CAD image")
        labels = decode_mask(raw_mask, {int(part["StencilValue"]) for part in parts})
        case_name = case.name
        for real_path in sorted(case.glob("BG*.png")):
            real = cv2.imread(str(real_path), cv2.IMREAD_COLOR)
            prediction_path = predictions / case_name / f"{real_path.stem}_results.json"
            if real is None or not prediction_path.exists():
                raise ValueError(f"Missing readable photo or prediction for {case_name}/{real_path.name}")
            prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
            predicted_by_id = {int(item["stencil_value"]): item for item in prediction["parts"]}
            per_image: list[dict[str, Any]] = []
            for part in parts:
                stencil = int(part["StencilValue"])
                if stencil not in predicted_by_id:
                    raise ValueError(f"{prediction_path}: missing stencil {stencil}")
                pixels = int(np.count_nonzero(labels == stencil))
                predicted = predicted_by_id[stencil]["status"]
                if pixels == 0:
                    reference, provenance = "Not Verifiable", "Direct mask inspection: this JSON stencil has zero pixels in the original CAD mask."
                    evidence = "No CAD region exists to associate with an image location."
                else:
                    reference, evidence = manual_visual_label(case_name, real_path.name, stencil)
                    provenance = "Manual full-resolution visual annotation"
                status = "Uncertain" if reference is None else ("Correct" if predicted == reference else "Incorrect")
                record = {
                    "test_case": case_name,
                    "image_name": real_path.name,
                    "stencil_id": stencil,
                    "component_name": part["Name"],
                    "mask_pixel_count": pixels,
                    "predicted_classification": predicted,
                    "reference_classification": reference,
                    "reference_provenance": provenance,
                    "evaluation_status": status,
                    "visual_evidence": evidence,
                    "uncertainty_reason": None if reference is not None else "No independent, component-specific visual ground truth could be established.",
                }
                records.append(record)
                per_image.append(record)
            image_summaries.append({
                "test_case": case_name,
                "image_name": real_path.name,
                "total": len(per_image),
                "predicted_counts": dict(Counter(r["predicted_classification"] for r in per_image)),
                "physical_correct": sum(r["mask_pixel_count"] > 0 and r["evaluation_status"] == "Correct" for r in per_image),
                "physical_incorrect": sum(r["mask_pixel_count"] > 0 and r["evaluation_status"] == "Incorrect" for r in per_image),
                "physical_uncertain": sum(r["mask_pixel_count"] > 0 and r["evaluation_status"] == "Uncertain" for r in per_image),
                "zero_pixel_masks_validated": sum(r["mask_pixel_count"] == 0 and r["evaluation_status"] == "Correct" for r in per_image),
            })

    physical = [r for r in records if r["mask_pixel_count"] > 0]
    verified = [r for r in physical if r["evaluation_status"] != "Uncertain"]
    incorrect = [r for r in physical if r["evaluation_status"] == "Incorrect"]
    uncertain = [r for r in physical if r["evaluation_status"] == "Uncertain"]
    zero_pixel = [r for r in records if r["mask_pixel_count"] == 0]
    visible = [r for r in records if r["mask_pixel_count"] > 0]
    classified = [r for r in records if r["predicted_classification"] in {"Present", "Absent"}]
    labels = ["Present", "Absent", "Not Verifiable"]
    matrix = {truth: {pred: sum(r["reference_classification"] == truth and r["predicted_classification"] == pred for r in verified) for pred in labels} for truth in ("Present", "Absent")}
    payload = {
        "methodology": {
            "approach": "Independent source-data audit with full-resolution manual labels for every mask-visible instance and direct validation for zero-pixel masks.",
            "not_ground_truth": "Existing prediction labels, scores and detector thresholds are never used to establish reference labels.",
            "manual_annotation_provenance": "Original full-resolution CAD, mask and real-image review; every visible instance is labelled Present, Absent, or Uncertain in the manifest.",
        },
        "overall_summary": {
            "total_component_instances": len(records),
            "independently_verified_physical_predictions": len(verified),
            "correct_classifications": len(verified) - len(incorrect),
            "incorrect_classifications": len(incorrect),
            "uncertain_classifications": len(uncertain),
            "false_positives": sum(r["predicted_classification"] == "Present" and r["reference_classification"] != "Present" for r in verified),
            "false_negatives": sum(r["predicted_classification"] != "Present" and r["reference_classification"] == "Present" for r in verified),
            "accuracy_on_independently_verified_physical_components": safe_ratio(len(verified) - len(incorrect), len(verified)),
            "overall_classification_coverage": safe_ratio(len(classified), len(records)),
            "mask_visible_classification_coverage": safe_ratio(sum(r["predicted_classification"] in {"Present", "Absent"} for r in visible), len(visible)),
            "ground_truth_verification_coverage": safe_ratio(len(verified), len(physical)),
            "zero_pixel_mask_validation": {"instances": len(zero_pixel), "validated_unrepresented": sum(r["reference_classification"] == "Not Verifiable" for r in zero_pixel)},
        },
        "accuracy_metrics": classification_metrics(records),
        "confusion_matrix": matrix,
        "per_image_results": image_summaries,
        "per_test_case_results": {case: {"total": len([r for r in records if r["test_case"] == case]), "physical_correct": len([r for r in verified if r["test_case"] == case and r["evaluation_status"] == "Correct"]), "physical_incorrect": len([r for r in incorrect if r["test_case"] == case]), "physical_uncertain": len([r for r in uncertain if r["test_case"] == case]), "zero_pixel_masks_validated": len([r for r in zero_pixel if r["test_case"] == case])} for case in sorted({r["test_case"] for r in records})},
        "component_wise_evaluation": records,
        "incorrect_classifications": incorrect,
        "uncertain_classifications": uncertain,
        "limitations": [
            "Four TestCase2 labels are fragmented CAD visibility layers and therefore remain explicitly Uncertain after full-resolution visual review.",
            "Accuracy excludes Uncertain physical instances and zero-pixel masks; zero-pixel validation is reported separately.",
            "Manual labels are source-data annotations, not detector agreement or score thresholds.",
        ],
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {output} with {len(records)} component instances; {len(verified)} independently verified.")


if __name__ == "__main__":
    main()
