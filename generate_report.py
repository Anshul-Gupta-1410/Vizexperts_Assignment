"""Generate one self-contained, print-ready inspection report from existing outputs."""
from __future__ import annotations

import base64
import html
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
REPORTS = [
    ("AI_sample_CAD", "BG_00.png", "AI_sample_CAD/BG_00_results.json"),
    ("AI_sample_CAD", "BG_00_TestImage.png", "AI_sample_CAD/BG_00_TestImage_results.json"),
    ("AI_sample_CAD", "BG_00_TestImage2.png", "AI_sample_CAD/BG_00_TestImage2_results.json"),
    ("AI_sample_CAD", "BG_00_TestImage3.png", "AI_sample_CAD/BG_00_TestImage3_results.json"),
    ("TestCase2", "BG_00.png", "TestCase2/BG_00_results.json"),
]
STATUS_CLASS = {"Present": "present", "Absent": "absent", "Not Verifiable": "unverified"}


def text(value: object) -> str:
    return html.escape(str(value if value is not None else "—"))


def data_uri(path: Path, crop_box: tuple[int, int, int, int] | None = None) -> str:
    """Embed an image, with an optional CAD-coordinate crop shared by both views."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    if crop_box:
        x0, y0, x1, y1 = crop_box
        image = image[y0:y1, x0:x1]
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError(f"Could not encode {path}")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def status(value: str) -> str:
    return f'<span class="status {STATUS_CLASS.get(value, "unverified")}">{text(value)}</span>'


def component_crop(case: str, stencil: int, image_shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Create a generous, shared CAD/photo crop around an expected stencil region."""
    case_dir = ROOT / "AI_sample_CAD" / ("TestCase2" if case == "TestCase2" else "")
    masks = list(case_dir.glob("*.bmp"))
    if not masks:
        return None
    raw = cv2.imread(str(masks[0]), cv2.IMREAD_UNCHANGED)
    planes = [raw] if raw.ndim == 2 else [raw[:, :, index] for index in range(raw.shape[2])]
    labels = max(planes, key=lambda plane: int(np.count_nonzero(plane == stencil)))
    points = cv2.findNonZero((labels == stencil).astype(np.uint8))
    if points is None:
        return None
    x, y, width, height = cv2.boundingRect(points)
    # A broad square context prevents an over-zoomed view and stays consistent
    # between the CAD and photo because their validated native grids match.
    side = max(600, int(max(width, height) * 4.8))
    center_x, center_y = x + width / 2, y + height / 2
    x0 = max(0, min(image_shape[1] - side, round(center_x - side / 2)))
    y0 = max(0, min(image_shape[0] - side, round(center_y - side / 2)))
    return x0, y0, min(image_shape[1], x0 + side), min(image_shape[0], y0 + side)


def pair(case: str, image_name: str, crop_box: tuple[int, int, int, int] | None = None) -> str:
    stem = Path(image_name).stem
    folder = OUT / case
    cad = data_uri(folder / f"{stem}_cad_annotated.png", crop_box)
    real = data_uri(folder / f"{stem}_real_annotated.png", crop_box)
    caption = "Absent-component context crop" if crop_box else "Annotated inspection image"
    return f'''<div class="image-pair">
      <figure><img src="{cad}" alt="CAD {text(image_name)}"><figcaption>CAD — {caption}</figcaption></figure>
      <figure><img src="{real}" alt="Real photograph {text(image_name)}"><figcaption>Real photograph — {caption}</figcaption></figure>
    </div>'''


def part_table(parts: list[dict]) -> str:
    rows = []
    for part in parts:
        score = part["similarity_score"]
        rows.append(
            "<tr>"
            f"<td>{part['stencil_value']}</td><td>{text(part['part_name'])}</td>"
            f"<td>{status(part['status'])}</td>"
            f"<td>{'—' if score is None else f'{score:.3f}'}</td>"
            f"<td>{part['pixels']:,}</td><td>{text(part['reason'])}</td></tr>"
        )
    return """<table><thead><tr><th>Stencil</th><th>Component</th><th>Status</th>
      <th>Similarity</th><th>Mask pixels</th><th>Detection reason</th></tr></thead><tbody>""" + "".join(rows) + "</tbody></table>"


def report_html(audit: dict, reports: list[dict]) -> str:
    summary = audit["overall_summary"]
    metrics = audit["accuracy_metrics"]
    evaluations = audit["component_wise_evaluation"]
    counts = Counter(item["predicted_classification"] for item in evaluations)
    absent = [item for item in evaluations if item["predicted_classification"] == "Absent"]
    uncertain = [item for item in evaluations if item["predicted_classification"] == "Not Verifiable"]
    zero_mask = [item for item in uncertain if item["mask_pixel_count"] == 0]
    visible_uncertain = [item for item in uncertain if item["mask_pixel_count"] > 0]
    image_rows = "".join(
        f"<tr><td>{text(row['test_case'])}</td><td>{text(row['image_name'])}</td>"
        f"<td>{row['predicted_counts'].get('Present', 0)}</td><td>{row['predicted_counts'].get('Absent', 0)}</td>"
        f"<td>{row['predicted_counts'].get('Not Verifiable', 0)}</td><td>{row['total']}</td></tr>"
        for row in audit["per_image_results"]
    )
    detail_sections = "".join(
        f'''<article class="scene"><div class="scene-kicker">INSPECTED PHOTOGRAPH {index + 1:02d}</div>
        <h3>{text(report['case'])} / {text(report['image'])}</h3>
        <div class="scene-counts"><span>{report['summary']['present']} present</span><span>{report['summary']['absent']} absent</span>
        <span>{report['summary']['not_verifiable']} not verifiable</span></div>{pair(report['case'], report['image'])}{part_table(report['parts'])}</article>'''
        for index, report in enumerate(reports)
    )
    absent_groups = []
    for item in absent:
        source = OUT / item["test_case"] / f"{Path(item['image_name']).stem}_real_annotated.png"
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        crop = component_crop(item["test_case"], item["stencil_id"], image.shape[:2]) if image is not None else None
        absent_groups.append(
            f"<article class='closeup'><h3>{text(item['test_case'])} / {text(item['image_name'])} — "
            f"Stencil {item['stencil_id']}: {text(item['component_name'])}</h3>"
            f"{pair(item['test_case'], item['image_name'], crop)}</article>"
        )
    absent_notes = "".join(
        f"<li><b>{text(item['test_case'])} / {text(item['image_name'])} — {item['stencil_id']} {text(item['component_name'])}</b><br>{text(item['visual_evidence'])}</li>"
        for item in absent
    )
    visible_notes = "".join(
        f"<li><b>{item['stencil_id']} {text(item['component_name'])}</b>: {text(item['visual_evidence'])} "
        f"<span>{text(item['uncertainty_reason'])}</span></li>" for item in visible_uncertain
    )
    matrix = audit["confusion_matrix"]
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CAD Component Inspection Report</title><style>
@page {{ size:A4 portrait; margin:12mm 11mm 14mm; }}
:root{{--ink:#202b3a;--navy:#193452;--teal:#147d87;--amber:#e29d35;--paper:#fffdfa;--wash:#f4f7f6;--line:#d8e0de;--green:#18864b;--red:#bc3f37;--grey:#697586}}
*{{box-sizing:border-box}}body{{margin:0;background:#e8eeee;color:var(--ink);font:14px/1.5 Arial,sans-serif}}main{{max-width:1120px;margin:28px auto;background:var(--paper);box-shadow:0 12px 45px #19345224;padding:48px 58px}}header{{border-bottom:4px solid var(--amber);padding-bottom:22px;display:flex;justify-content:space-between;gap:20px;align-items:flex-end}}.label,.scene-kicker{{color:var(--teal);font-size:10px;font-weight:700;letter-spacing:1.5px}}h1,h2,h3{{color:var(--navy);line-height:1.18}}h1{{font-size:34px;margin:5px 0}}h2{{font-size:23px;border-bottom:1px solid var(--line);padding:20px 0 8px;margin:24px 0 13px}}h3{{font-size:17px;margin:7px 0 9px}}.subtitle{{max-width:660px;margin:0;color:#536373}}.report-meta{{font-size:12px;text-align:right;color:#536373}}.report-meta b{{color:var(--navy)}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.card{{background:var(--wash);border-top:3px solid var(--teal);padding:13px 14px}}.card b{{display:block;color:var(--navy);font-size:25px}}.card span{{font-size:11px;color:#596a78}}.legend{{display:flex;gap:16px;flex-wrap:wrap;margin:12px 0;font-size:12px}}.legend span:before{{content:'';display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;background:currentColor}}.chart{{display:flex;height:145px;align-items:end;gap:26px;border-bottom:1px solid var(--line);padding:8px 22px 0;margin:13px 0}}.bar{{width:88px;text-align:center;font-size:11px;color:#5b6977}}.bar i{{display:block;margin:auto;background:var(--teal);min-height:3px}}.bar.present i{{background:var(--green)}}.bar.absent i{{background:var(--red)}}.bar.unverified i{{background:var(--grey)}}.bar b{{display:block;color:var(--ink);margin-top:5px}}.method{{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}}.method div,.callout{{background:#f5f9f8;border-left:3px solid var(--teal);padding:11px 13px}}.scene{{border-top:2px solid var(--navy);padding-top:16px;margin:25px 0}}.closeup{{border-top:1px solid var(--line);padding-top:12px;margin:22px 0;break-inside:avoid;page-break-inside:avoid}}.scene-counts{{display:flex;gap:10px;flex-wrap:wrap;font-size:12px;margin-bottom:12px}}.scene-counts span{{background:#edf2f1;padding:4px 8px}}.image-pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0;break-inside:avoid;page-break-inside:avoid}}figure{{margin:0;border:1px solid var(--line);padding:7px;background:#fff;break-inside:avoid;page-break-inside:avoid}}figure img{{display:block;width:100%;max-height:350px;object-fit:contain;background:#f4f6f5}}figcaption{{font-size:11px;color:#60717f;padding:6px 2px 0}}table{{width:100%;border-collapse:collapse;font-size:11px;margin:14px 0}}th,td{{border:1px solid var(--line);padding:6px;vertical-align:top;text-align:left}}th{{background:#e6efed;color:var(--navy)}}tr:nth-child(even){{background:#fafcfa}}thead{{display:table-header-group}}tr{{break-inside:avoid;page-break-inside:avoid}}.status{{font-weight:700;white-space:nowrap}}.present{{color:var(--green)}}.absent{{color:var(--red)}}.unverified{{color:var(--grey)}}.columns{{columns:2;column-gap:30px}}.columns li{{break-inside:avoid;margin:0 0 12px}}.columns span{{color:#657382;font-size:12px}}.footnote{{font-size:12px;color:#647482;border-left:3px solid var(--amber);padding-left:10px}}@media(max-width:700px){{main{{padding:27px 20px;margin:0}}.cards,.method{{grid-template-columns:repeat(2,1fr)}}.image-pair{{grid-template-columns:1fr}}}}@media print{{*{{-webkit-print-color-adjust:exact!important;print-color-adjust:exact!important}}body{{background:#fff;font-size:9pt}}main{{max-width:none;margin:0;padding:0;box-shadow:none}}h1{{font-size:27pt}}h2{{font-size:17pt;break-after:avoid;margin:17px 0 9px;padding-top:14px}}h3{{font-size:12pt;break-after:avoid}}.cards{{gap:4mm}}.card{{padding:3mm}}.card b{{font-size:16pt}}.image-pair{{gap:4mm}}figure img{{max-height:72mm}}table{{font-size:7.1pt}}th,td{{padding:1.35mm}}.scene{{margin:18px 0;break-inside:auto;page-break-inside:auto}}.closeup{{break-inside:avoid;page-break-inside:avoid}}}}
</style></head><body><main><header><div><div class="label">TECHNICAL INSPECTION REPORT</div><h1>CAD Component Presence Inspection</h1><p class="subtitle">A component-level comparison of CAD assemblies and supplied photographs, with conservative present, absent, and uncertainty decisions.</p></div><div class="report-meta"><b>Problem Statement 1</b><br>Prepared from generated inspection outputs<br>CPU-based OpenCV workflow</div></header>
<section><h2>1. Project Overview</h2><p>The project identifies whether JSON-mapped CAD components are present or absent in real assembly photographs. CAD stencil masks isolate expected regions; the inspection records supporting evidence and retains uncertainty where a single view cannot establish a component-specific result.</p></section>
<section><h2>2. Inspection Summary</h2><div class="cards"><div class="card"><b>{summary['total_component_instances']}</b><span>Component instances</span></div><div class="card"><b>{counts['Present']}</b><span>Present predictions</span></div><div class="card"><b>{counts['Absent']}</b><span>Absent predictions</span></div><div class="card"><b>{counts['Not Verifiable']}</b><span>Not verifiable</span></div></div><div class="legend"><span class="present">Present</span><span class="absent">Absent</span><span class="unverified">Not Verifiable</span></div><h3>Classification distribution</h3><div class="chart"><div class="bar present"><i style="height:{counts['Present']/160*125:.0f}px"></i><b>{counts['Present']}</b>Present</div><div class="bar absent"><i style="height:{max(3, counts['Absent']/160*125):.0f}px"></i><b>{counts['Absent']}</b>Absent</div><div class="bar unverified"><i style="height:{counts['Not Verifiable']/160*125:.0f}px"></i><b>{counts['Not Verifiable']}</b>Not Verifiable</div></div><p><b>Overall classification coverage:</b> {summary['overall_classification_coverage']:.2%} &nbsp; <b>Mask-visible coverage:</b> {summary['mask_visible_classification_coverage']:.2%}</p><table><thead><tr><th>Test case</th><th>Photograph</th><th>Present</th><th>Absent</th><th>Not verifiable</th><th>Total</th></tr></thead><tbody>{image_rows}</tbody></table></section>
<section><h2>3. Inspection Methodology</h2><div class="method"><div><b>Mask decoding</b><br>JSON stencil values validate the correct supplied mask channel.</div><div><b>Registration</b><br>Native silhouette alignment is validated; SIFT/RANSAC is used only when necessary.</div><div><b>Reference comparison</b><br>Where a known-good baseline is explicitly supplied, ECC aligns the test image and compensated local appearance change is measured. The baseline image is a self-comparison, so its score of 1.000 records the known-good reference condition rather than independent presence evidence.</div><div><b>Standalone comparison</b><br>Boundary, gradient, local chamfer, and repeated-part evidence are combined conservatively. Similarity values are method-specific evidence scores, not calibrated confidence probabilities.</div></div></section>
<section><h2>4. Detailed Inspection Results</h2><p class="footnote">Each photograph is shown with its annotated CAD and real-image pair. The following tables contain every one of the 160 component decisions.</p>{detail_sections}</section>
<section><h2>5. Missing Component Analysis</h2><p>Each absent component has its own CAD/photo crop. Matching crop coordinates preserve consistent framing and include surrounding hardware for context.</p>{''.join(absent_groups)}<ul>{absent_notes}</ul></section>
<section><h2>6. Unverifiable Component Analysis</h2><h3>Zero-pixel stencil entries ({len(zero_mask)})</h3><p>These components are not represented in their supplied mask and are not treated as absent.</p><h3>Visible but unresolved components ({len(visible_uncertain)})</h3><ul>{visible_notes}</ul></section>
<section><h2>7. Evaluation and Validation</h2><div class="cards"><div class="card"><b>{summary['correct_classifications']}/{summary['independently_verified_physical_predictions']}</b><span>Verified agreement</span></div><div class="card"><b>{summary['ground_truth_verification_coverage']:.1%}</b><span>Verification coverage</span></div><div class="card"><b>{summary['overall_classification_coverage']:.1%}</b><span>Overall coverage</span></div><div class="card"><b>{summary['mask_visible_classification_coverage']:.1%}</b><span>Mask-visible coverage</span></div></div><h3>Class-specific metrics</h3><table><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-score</th></tr></thead><tbody><tr><th>Present</th><td>{metrics['present']['precision']:.2f}</td><td>{metrics['present']['recall']:.2f}</td><td>{metrics['present']['f1_score']:.2f}</td></tr><tr><th>Absent</th><td>{metrics['absent']['precision']:.2f}</td><td>{metrics['absent']['recall']:.2f}</td><td>{metrics['absent']['f1_score']:.2f}</td></tr></tbody></table><h3>Confusion matrix</h3><table><thead><tr><th>Reference / prediction</th><th>Present</th><th>Absent</th><th>Not Verifiable</th></tr></thead><tbody>{''.join(f"<tr><th>{key}</th><td>{value['Present']}</td><td>{value['Absent']}</td><td>{value['Not Verifiable']}</td></tr>" for key, value in matrix.items())}</tbody></table><p class="footnote">Official ground truth was not supplied. These metrics compare predictions with dataset-specific visual reference labels and are not a universal accuracy claim.</p></section>
<section><h2>8. Alternative Approaches Evaluated</h2><p>Adaptive morphology, assembly-graph analysis, multi-scale template matching, HOG, LBP, SSIM, and ORB were evaluated on unresolved stencil regions. DINOv2-small produced comparable similarity for known present hardware and absent holes. MobileSAM attained only 0.06% to 0.63% target-stencil purity for the four unresolved components. These methods were not integrated because they did not improve reliable component-level attribution and would introduce false-positive risk or additional dependencies.</p></section>
<section><h2>9. Assumptions and Limitations</h2><ul>{''.join(f'<li>{text(item)}</li>' for item in audit['limitations'])}<li>Single-view imagery cannot establish hidden or fully occluded components.</li><li>Comparable viewpoints and valid registration are required for local evidence comparison.</li></ul></section>
<section><h2>10. Conclusion</h2><p>The inspection report preserves visual evidence and reports presence, absence, and uncertainty at component level. The production detector remains lightweight and CPU-compatible, depending only on OpenCV and NumPy.</p></section>
</main></body></html>'''


def main() -> None:
    audit = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    reports = [json.loads((OUT / relative).read_text(encoding="utf-8")) for _, _, relative in REPORTS]
    destination = OUT / "report.html"
    destination.write_text(report_html(audit, reports), encoding="utf-8")
    print(f"Wrote {destination} with {sum(len(item['parts']) for item in reports)} component rows.")


if __name__ == "__main__":
    main()
