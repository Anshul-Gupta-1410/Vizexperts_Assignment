# CAD Component Presence Inspection

## Project Overview

This project implements Problem Statement 1 of the Vizexperts AI Developer Intern assignment: identify whether CAD assembly components are present or absent in real photographs. It uses CAD renders, stencil masks, and JSON part mappings to produce component-level classifications and annotated CAD/photo images.

The solution uses traditional OpenCV and NumPy techniques only. It requires no model training, GPU, external API, or cloud service.

## Approach

1. Discovers assembly cases containing a JSON part map, CAD render, stencil mask, and real photographs.
2. Decodes the mask channel by verifying JSON stencil-value coverage, then extracts one region per component.
3. Validates native CAD/photo alignment using silhouette coverage. If needed, it falls back to validated SIFT/RANSAC registration.
4. When a complete real reference is available, aligns the test image with ECC and compares local appearance against the reference with neighbourhood compensation for lighting variation.
5. Without a reference, uses CAD/photo boundary matching, gradient correlation, a bounded local chamfer search, and repeated-component comparison. Evidence that is insufficient or fragmented is reported as `Not Verifiable`.
6. Produces annotated images and JSON/CSV component reports.

Reference-based inspection is useful for detecting local removals. Reference-free inspection supports cases such as TestCase2, while remaining conservative for layers that cannot be visually separated in one view.

## Project Structure

```text
Vizexperts/
├── AI_sample_CAD/             # supplied CAD renders, masks, JSON, photographs
│   └── TestCase2/
├── outputs/                   # generated annotations, reports, evaluation
├── main.py                    # detector
├── evaluate.py                # independent evaluation audit
├── requirements.txt
└── README.md
```

## Installation and Execution

Tested with Python 3.11, NumPy, and OpenCV on CPU.

```powershell
python -m pip install -r requirements.txt
python main.py --dataset AI_sample_CAD --output outputs
python evaluate.py --dataset AI_sample_CAD --predictions outputs --output outputs/result.json
```

## Output Interpretation

- Green: `Present`
- Red: `Absent`
- Grey: `Not Verifiable`
- Stencil IDs on annotations identify JSON-mapped components.

For each real image, `outputs/<case>/` contains annotated CAD and real PNG files plus component-level JSON and CSV reports. `outputs/result.json` is the consolidated evaluation report.

Similarity scores are method-specific evidence scores, not calibrated probabilities.

## Results

| Image | Present | Absent | Not Verifiable |
| --- | ---: | ---: | ---: |
| Main `BG_00.png` | 29 | 0 | 3 |
| `BG_00_TestImage.png` | 28 | 1 | 3 |
| `BG_00_TestImage2.png` | 28 | 1 | 3 |
| `BG_00_TestImage3.png` | 28 | 1 | 3 |
| `TestCase2/BG_00.png` | 16 | 2 | 14 |
| **Total** | **129** | **5** | **26** |

The evaluation report accounts for 160 component instances:

- Mask-visible instances: 138
- Present predictions: 129
- Absent predictions: 5
- Unrepresented mask instances: 22
- Uncertain visible instances: 4
- Overall classification coverage: 83.75%
- Mask-visible classification coverage: 97.10%
- Agreement with assigned visual reference labels: 134/134 (100%)
- Present and Absent precision, recall, and F1-score against assigned labels: 1.0 for both classes

Official ground-truth labels were not supplied. The evaluation compares predictions against dataset-specific visual reference annotations. Uncertain and unrepresented components are reported separately from physical classification accuracy. These results are not independently certified or a claim of universal 100% accuracy.

## Controlled Robustness Checks

Controlled synthetic checks were run on a supplied altered image using the known-good reference: brightness/contrast adjustment, JPEG quality 70 compression, Gaussian noise (sigma 6), and 2-degree rotation with 0.96 scaling retained the intended missing-component detection. A dynamically selected mask-defined component was also removed by local inpainting and detected as absent.

These are controlled synthetic tests, not additional real-world validation datasets.

## Alternative Approaches Evaluated

Additional component-local experiments were run on the four unresolved TestCase2 stencil regions. Adaptive morphological reconstruction, assembly-graph neighbourhood analysis, multi-scale template matching, HOG, LBP, SSIM, and ORB were evaluated alongside the production geometric evidence. The fragmented stencil regions could not be reconstructed into isolated component silhouettes, and high local scores frequently belonged to adjacent plates, holes, or hardware rather than the intended stencil.

CPU experiments also evaluated DINOv2-small dense/local feature similarity and MobileSAM point-prompted segmentation using full-resolution local crops. DINOv2 produced comparable CAD-to-photo similarity for known present hardware and known absent holes, so its scores were not reliable presence evidence. For the four unresolved components, MobileSAM achieved only 0.06% to 0.63% target-stencil purity; its predicted regions were almost entirely associated with neighbouring stencil regions. These approaches were not integrated because they did not improve reliable component-level classification and would add dependencies or false-positive risk. The evaluated methods could not reliably classify these components from the supplied images and masks; this does not establish that they are theoretically unclassifiable.

The production implementation remains lightweight, CPU-compatible, and depends only on OpenCV and NumPy.

## Assumptions and Limitations

- Inspection is single-view: hidden or fully occluded components cannot be established from the supplied view.
- Twenty-two instances have no corresponding stencil pixels and are explicitly reported rather than treated as absent.
- Four TestCase2 components have disconnected mask fragments that cannot be reliably associated with an isolated physical part.
- Reference-based inspection assumes a known-good baseline; the supplied multi-image case uses `BG_00.png` as its baseline.
- Comparable viewpoints are required. Large perspective changes, severe occlusion, or registration failure can reduce reliability.
- Lighting, material, and background variation can affect traditional image matching.
- Results apply to the supplied dataset and recorded controlled tests. Unseen assemblies require further validation.

Conservative uncertainty handling avoids unsupported presence/absence claims, which is important for industrial quality inspection.
