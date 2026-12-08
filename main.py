"""Mask-guided, traditional-CV inspection for the supplied CAD assemblies.

Run: python main.py --dataset AI_sample_CAD --output outputs
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


GREEN, RED, GREY = (45, 180, 45), (40, 40, 230), (135, 135, 135)


@dataclass
class Result:
    part_name: str
    stencil_value: int
    status: str
    similarity_score: Optional[float]
    pixels: int
    reason: str


def read_parts(json_path: Path) -> list[dict]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    # The top-level key is not reliable: TestCase2's key differs from its mask name.
    entries = next((v for v in data.values() if isinstance(v, list)), [])
    if not entries or not all(isinstance(p, dict) and "Name" in p and "StencilValue" in p for p in entries):
        raise ValueError(f"{json_path}: expected a non-empty list of parts with Name and StencilValue")
    values = [int(p["StencilValue"]) for p in entries]
    if len(values) != len(set(values)) or any(v <= 0 for v in values):
        raise ValueError(f"{json_path}: stencil values must be unique positive integers")
    return sorted(entries, key=lambda p: int(p["StencilValue"]))


def mask_values(mask: np.ndarray, expected_values: set[int]) -> np.ndarray:
    """Decode the stencil plane and verify it against JSON stencil values."""
    if mask.ndim == 2:
        return mask
    # Do not select a channel merely because it has many colours.  The correct
    # stencil plane is the one that contains the greatest area of JSON IDs.
    scores = [sum(int(np.count_nonzero(mask[:, :, i] == value)) for value in expected_values)
              for i in range(mask.shape[2])]
    channel = int(np.argmax(scores))
    if scores[channel] == 0:
        raise ValueError("None of the mask channels contains any JSON stencil value")
    return mask[:, :, channel]


def find_cases(dataset: Path) -> list[Path]:
    cases = []
    for json_path in dataset.rglob("*.json"):
        parent = json_path.parent
        if list(parent.glob("*.bmp")) and list(parent.glob("FG*")):
            cases.append(parent)
    return sorted(set(cases), key=lambda p: str(p))


def initial_cad_to_real(cad: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Estimate CAD->photo transform, accepting only geometrically sane SIFT fits."""
    cg, rg = cv2.cvtColor(cad, cv2.COLOR_BGR2GRAY), cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
    # CAD renders in this format have a black background.  When the files share
    # a grid, validate identity directly against the photographed assembly
    # silhouette before attempting brittle cross-domain feature matching.
    if cad.shape[:2] == real.shape[:2]:
        border = np.r_[rg[:50].ravel(), rg[-50:].ravel(), rg[:, :50].ravel(), rg[:, -50:].ravel()]
        cad_object = cg > 12
        real_object = rg < np.median(border) - 20
        if cad_object.any() and float(np.mean(real_object[cad_object])) >= 0.90:
            print("registration: accepted native pixel alignment from silhouette overlap")
            return np.eye(3, dtype=np.float64)
    try:
        sift = cv2.SIFT_create(nfeatures=2500)
        ka, da = sift.detectAndCompute(cg, None)
        kb, db = sift.detectAndCompute(rg, None)
        if da is not None and db is not None:
            pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
            good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.70 * pair[1].distance]
            if len(good) >= 8:
                src = np.float32([ka[m.queryIdx].pt for m in good])
                dst = np.float32([kb[m.trainIdx].pt for m in good])
                H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
                inlier_count = int(inliers.sum()) if inliers is not None else 0
                if H is not None and inlier_count >= 10 and inlier_count / len(good) >= 0.35:
                    projected = cv2.perspectiveTransform(np.float32([[[0, 0], [cad.shape[1], 0], [cad.shape[1], cad.shape[0]], [0, cad.shape[0]]]]), H)[0]
                    area = abs(cv2.contourArea(projected))
                    scale = area / float(cad.shape[0] * cad.shape[1])
                    reprojection = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
                    error = np.median(np.linalg.norm(reprojection[inliers.ravel().astype(bool)] - dst[inliers.ravel().astype(bool)], axis=1))
                    if np.isfinite(projected).all() and 0.20 <= scale <= 5.0 and error <= 4.0:
                        return H
    except cv2.error:
        print("warning: CAD/photo feature registration failed; using image-scale mapping")
    # A predictable, resolution-only fallback is safer than inventing an object
    # bounding box from a cluttered photograph.  It is identity for aligned inputs.
    sx, sy = real.shape[1] / cad.shape[1], real.shape[0] / cad.shape[0]
    print("warning: CAD/photo registration did not pass validation; using image-scale mapping")
    return np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=np.float64)


def align_to_reference(reference: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Align a photo to its real-photo reference using ECC (translation/affine)."""
    ref = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, 900.0 / max(ref.shape))
    small_ref = cv2.resize(ref, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
        cv2.findTransformECC(small_ref, small_img, warp, cv2.MOTION_AFFINE, criteria, None, 5)
        warp[:, 2] /= scale
        aligned = cv2.warpAffine(test, warp, (reference.shape[1], reference.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        return aligned, warp
    except cv2.error:
        print("warning: reference ECC registration failed; using unwarped image")
        return test, np.eye(2, 3, dtype=np.float32)


def component_geometry(region: np.ndarray, cad_edges: np.ndarray, real_distance: np.ndarray,
                       cad_gradient: np.ndarray, real_gradient: np.ndarray) -> tuple[float, float]:
    """Compare component-specific CAD boundaries with photo boundaries.

    A hole can have high edge density, hence raw density alone is intentionally
    not used: expected CAD edges must occur at the same shape/location in photo.
    """
    support = cv2.dilate(region.astype(np.uint8), np.ones((9, 9), np.uint8), 1).astype(bool)
    expected = cad_edges & support
    if expected.sum() < 12:
        expected = cv2.Canny((region.astype(np.uint8) * 255), 40, 100) > 0
    if expected.sum() < 12:
        return 0.0, 0.0
    yy, xx = np.where(expected)
    # A fixed sample cap keeps large structural masks practical on CPU while
    # retaining their perimeter distribution.
    if len(yy) > 20000:
        sample = np.linspace(0, len(yy) - 1, 20000, dtype=np.int32)
        yy, xx = yy[sample], xx[sample]
    # Local CAD/photo registrations can drift by a few pixels despite a correct
    # global transform.  Search only a ±3px neighbourhood to avoid matching a
    # different nearby component.
    edge_match = 0.0
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            valid = (yy + dy >= 0) & (yy + dy < real_distance.shape[0]) & (xx + dx >= 0) & (xx + dx < real_distance.shape[1])
            if valid.any():
                edge_match = max(edge_match, float(np.mean(real_distance[yy[valid] + dy, xx[valid] + dx] <= 3.0)))
    # Normalised gradient correlation distinguishes a filled/hexagonal fastener
    # from an empty round hole even when both have a contour.
    mag_c = cad_gradient[support]
    mag_r = real_gradient[support]
    if mag_c.std() < 1e-4 or mag_r.std() < 1e-4:
        correlation = 0.0
    else:
        correlation = float(np.corrcoef(mag_c, mag_r)[0, 1])
    return edge_match, max(0.0, correlation)


def fragmentation_note(region: np.ndarray) -> Optional[str]:
    """Explain when a stencil value is only scattered occlusion fragments."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8))
    if count <= 2:
        return None
    total = int(region.sum())
    largest = int(stats[1:, cv2.CC_STAT_AREA].max())
    if total and largest / total < 0.35:
        return f"CAD mask is fragmented into {count - 1} disconnected visible pieces; no isolated component silhouette"
    return None


def part_family(name: str) -> str:
    """A conservative, data-derived grouping key for repeated JSON components."""
    return re.sub(r"\s+", " ", re.sub(r"\d+(?:\.\d+)?", "", name.lower().replace("_", " ").replace("-", " "))).strip()


def inspect_parts(parts: list[dict], labels: np.ndarray, cad: np.ndarray, photo: np.ndarray,
                  reference: Optional[np.ndarray]) -> list[Result]:
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    if reference is None:
        difference = None
    else:
        reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        # Remove global brightness/contrast drift before assessing component-local
        # change.  Local comparison below still catches a removed part.
        scale = float(np.std(reference_gray) / max(np.std(gray), 1.0))
        offset = float(np.mean(reference_gray) - scale * np.mean(gray))
        normalised = np.clip(gray.astype(np.float32) * scale + offset, 0, 255).astype(np.uint8)
        difference = cv2.absdiff(normalised, reference_gray)
    # With no complete real reference, an isolated weak match is ambiguity, not
    # proof of absence.  Repeated, similarly-sized CAD regions provide a useful
    # internal control: a true missing member separates from its present peers.
    geometry: dict[int, tuple[float, float, int]] = {}
    texture: dict[int, float] = {}
    foreground_coverage: dict[int, float] = {}
    if difference is None:
        cad_gray = cv2.cvtColor(cad, cv2.COLOR_BGR2GRAY)
        cad_edges = cv2.Canny(cv2.GaussianBlur(cad_gray, (5, 5), 0), 35, 110) > 0
        photo_edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 110) > 0
        photo_distance = cv2.distanceTransform((~photo_edges).astype(np.uint8), cv2.DIST_L2, 3)
        cad_gradient = cv2.magnitude(*np.gradient(cad_gray.astype(np.float32))[::-1])
        photo_gradient = cv2.magnitude(*np.gradient(gray.astype(np.float32))[::-1])
        border = np.r_[gray[:50].ravel(), gray[-50:].ravel(), gray[:, :50].ravel(), gray[:, -50:].ravel()]
        photo_foreground = gray < np.median(border) - 20
        for part in parts:
            value = int(part["StencilValue"])
            region = labels == value
            pixels = int(region.sum())
            if pixels >= 20:
                edge_match, gradient_match = component_geometry(region, cad_edges, photo_distance, cad_gradient, photo_gradient)
                geometry[value] = (round(0.7 * edge_match + 0.3 * gradient_match, 3), edge_match, pixels)
                # Texture is deliberately peer-relative below.  It is not used as
                # a blanket "large region means present" rule.
                texture[value] = float(min(1.0, 5.0 * photo_edges[region].mean() + np.std(gray[region]) / 80.0))
                foreground_coverage[value] = float(np.mean(photo_foreground[region]))

    peer_thresholds: dict[int, float] = {}
    for value, (score, _, pixels) in geometry.items():
        peers = [(v, s) for v, (s, _, p) in geometry.items() if pixels >= 500 and 0.78 * pixels <= p <= 1.28 * pixels]
        peer_scores = [s for _, s in peers]
        if len(peer_scores) >= 3 and max(peer_scores) >= 0.25 and min(peer_scores) <= 0.15 and max(peer_scores) - min(peer_scores) >= 0.18:
            peer_thresholds[value] = (max(peer_scores) + min(peer_scores)) / 2.0

    texture_states: dict[int, str] = {}
    for part in parts:
        value = int(part["StencilValue"])
        if value not in geometry or geometry[value][2] < 1000:
            continue
        _, _, pixels = geometry[value]
        family = part_family(part["Name"])
        peers = [int(other["StencilValue"]) for other in parts
                 if int(other["StencilValue"]) in texture
                 and geometry[int(other["StencilValue"])][2] >= 1000
                 and part_family(other["Name"]) == family
                 and 0.45 * pixels <= geometry[int(other["StencilValue"])][2] <= 2.2 * pixels]
        values = sorted(texture[v] for v in peers)
        if len(values) < 3:
            continue
        # The upper half gives a reference for a visibly assembled component.
        # A split is accepted only when the image itself has a clear gap.
        high_reference = float(np.mean(values[len(values) // 2:]))
        low_cutoff = 0.55 * high_reference
        if high_reference >= 0.45 and values[0] < low_cutoff:
            texture_states[value] = "Absent" if texture[value] < low_cutoff else ("Present" if texture[value] >= 0.70 * high_reference else "Not Verifiable")

    outcomes = []
    for part in parts:
        value = int(part["StencilValue"])
        region = labels == value
        pixels = int(region.sum())
        if pixels == 0:
            outcomes.append(Result(part["Name"], value, "Not Verifiable", None, 0, "Stencil value is not represented in the CAD mask"))
            continue
        if pixels < 12:
            outcomes.append(Result(part["Name"], value, "Not Verifiable", None, pixels, "Visible mask region is too small to inspect reliably"))
            continue
        if difference is not None:
            # Robust reference comparison: compensate global exposure with the
            # median change outside all labelled parts, then assess the region.
            local = float(np.mean(difference[region]))
            ring = cv2.dilate(region.astype(np.uint8), np.ones((15, 15), np.uint8), 1).astype(bool) & ~region
            baseline = float(np.mean(difference[ring])) if ring.any() else 0.0
            excess = max(0.0, local - baseline)
            changed = float(np.mean(difference[region] > max(20.0, baseline * 1.6)))
            score = float(np.clip(1.0 - (0.6 * excess / 45.0 + 0.4 * changed), 0, 1))
            status = "Absent" if excess > 16 and changed > 0.22 else "Present"
            reason = f"reference appearance change {local:.1f}; neighbourhood baseline {baseline:.1f}; changed area {changed:.2f}"
        else:
            metrics = geometry.get(value)
            fragments = fragmentation_note(region)
            if metrics is None:
                status, score, reason = "Not Verifiable", None, "region is too small for a reliable CAD/photo shape comparison"
            else:
                score, edge_match, _ = metrics
                threshold = peer_thresholds.get(value)
                # A high direct boundary match is sufficient positive evidence on
                # its own.  This catches visible single parts without converting a
                # weak or featureless region into a guessed classification.
                if edge_match >= 0.37:
                    status, reason = "Present", f"strong CAD/photo boundary match {edge_match:.2f}"
                elif texture_states.get(value) == "Absent":
                    status, reason = "Absent", f"peer-relative texture is missing ({texture[value]:.2f})"
                elif (pixels >= 1000 and foreground_coverage[value] >= 0.90
                      and np.std(gray[region]) <= 35 and edge_match >= 0.20):
                    status, reason = ("Present", f"real-assembly coverage {foreground_coverage[value]:.2f} "
                                      f"with local boundary support {edge_match:.2f}")
                elif texture_states.get(value) == "Present":
                    status, reason = "Present", f"peer-relative texture evidence {texture[value]:.2f}"
                elif threshold is None:
                    status, reason = "Not Verifiable", f"no comparable component group for independent absence decision (boundary match {edge_match:.2f})"
                elif score >= threshold:
                    status, reason = "Present", f"CAD/photo geometry score {score:.2f}, above peer threshold {threshold:.2f}"
                else:
                    status, reason = "Absent", f"CAD/photo geometry score {score:.2f}, below peer threshold {threshold:.2f}"
            if status == "Not Verifiable" and fragments:
                reason = fragments
        outcomes.append(Result(part["Name"], value, status, None if score is None else round(score, 3), pixels, reason))
    return outcomes


def paint(image: np.ndarray, labels: np.ndarray, results: list[Result], title: str) -> np.ndarray:
    out = image.copy()
    color_for = {"Present": GREEN, "Absent": RED, "Not Verifiable": GREY}
    for item in results:
        region = labels == item.stencil_value
        if not region.any():
            continue
        colour = color_for[item.status]
        overlay = out.copy()
        overlay[region] = colour
        out = cv2.addWeighted(out, 0.78, overlay, 0.22, 0)
        if region.sum() >= 150:
            n, _, stats, centers = cv2.connectedComponentsWithStats(region.astype(np.uint8))
            k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]) if n > 1 else 0
            if k:
                cx, cy = centers[k].astype(int)
                cv2.putText(out, str(item.stencil_value), (cx - 8, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 2, cv2.LINE_AA)
    cv2.putText(out, title, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(out, title, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 1, cv2.LINE_AA)
    return out


def run_case(case: Path, output: Path) -> None:
    mask_paths, cad_paths, json_paths = list(case.glob("*.bmp")), list(case.glob("FG*")), list(case.glob("*.json"))
    if len(mask_paths) != 1 or len(cad_paths) != 1 or len(json_paths) != 1:
        raise ValueError(f"{case}: expected exactly one BMP mask, FG image and JSON part map")
    mask_path, cad_path = mask_paths[0], cad_paths[0]
    real_paths = sorted(case.glob("BG*.png"))
    parts = read_parts(json_paths[0])
    raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw_mask is None:
        raise ValueError(f"Cannot read mask: {mask_path}")
    labels = mask_values(raw_mask, {int(p["StencilValue"]) for p in parts})
    cad = cv2.imread(str(cad_path), cv2.IMREAD_COLOR)
    if cad is None:
        raise ValueError(f"Cannot read CAD image: {cad_path}")
    real_images = {path: cv2.imread(str(path), cv2.IMREAD_COLOR) for path in real_paths}
    real_images = {path: image for path, image in real_images.items() if image is not None}
    real_paths = list(real_images)
    reference_path = next((p for p in real_paths if p.name == "BG_00.png"), None)
    reference = real_images[reference_path] if reference_path and len(real_paths) > 1 else None
    case_out = output / case.name
    case_out.mkdir(parents=True, exist_ok=True)
    for real_path in real_paths:
        photo = real_images[real_path]
        H = initial_cad_to_real(cad, photo)
        projected = cv2.warpPerspective(labels, H, (photo.shape[1], photo.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)
        cad_in_photo = cv2.warpPerspective(cad, H, (photo.shape[1], photo.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
        ref_for_test = None
        if reference is not None and real_path != reference_path:
            ref_for_test, warp = align_to_reference(reference, photo)
            # ECC maps the test photo into reference coordinates; transform every
            # CAD-derived item by the same affine before measuring differences.
            score_labels = cv2.warpAffine(projected, warp, (reference.shape[1], reference.shape[0]), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
            score_cad = cv2.warpAffine(cad_in_photo, warp, (reference.shape[1], reference.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
            photo_for_score = ref_for_test
        elif reference is not None and real_path == reference_path:
            # The supplied baseline is itself positive visual evidence for its
            # visible CAD regions; no registration is needed in this case.
            score_labels, score_cad, photo_for_score, ref_for_test = projected, cad_in_photo, photo, reference
        else:
            score_labels, score_cad = projected, cad_in_photo
            photo_for_score = photo
        results = inspect_parts(parts, score_labels, score_cad, photo_for_score, reference if ref_for_test is not None else None)
        stem = real_path.stem
        summary = {"total": len(results), "present": sum(x.status == "Present" for x in results), "absent": sum(x.status == "Absent" for x in results), "not_verifiable": sum(x.status == "Not Verifiable" for x in results)}
        payload = {"case": case.name, "image": real_path.name, "summary": summary, "parts": [asdict(r) for r in results]}
        (case_out / f"{stem}_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        with (case_out / f"{stem}_results.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
            writer.writeheader(); writer.writerows(asdict(r) for r in results)
        if not cv2.imwrite(str(case_out / f"{stem}_cad_annotated.png"), paint(cad, labels, results, f"CAD | {stem}")):
            raise OSError(f"Could not write CAD annotation for {real_path}")
        if not cv2.imwrite(str(case_out / f"{stem}_real_annotated.png"), paint(photo, projected, results, f"Real | {stem}")):
            raise OSError(f"Could not write real annotation for {real_path}")
        print(f"{case.name}/{real_path.name}: {summary}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CAD-mask guided part presence inspection")
    parser.add_argument("--dataset", default="AI_sample_CAD")
    parser.add_argument("--output", default="outputs")
    args = parser.parse_args()
    cases = find_cases(Path(args.dataset))
    if not cases:
        raise SystemExit("No case directories containing JSON, BMP mask and FG image were found.")
    for case in cases:
        run_case(case, Path(args.output))


if __name__ == "__main__":
    main()
