# TDD evidence: depth_validity (geometry v5)

## Source plan
No `*.plan.md`. Scope comes from the 11/13 meeting deck (pp. 11–12): `depth_validity` = PNG, 255 valid / 0 invalid, marking pixels whose depth is unreliable (reflection, missing values).

## User journey
As the placement / render part, I want to know which depth pixels are unreliable (missing, jumping at object edges, impossible below-floor depth from reflections), so that I do not place the character or decide occlusion from bad depth.

## Task report
| Stage | Commit | Command | Result |
|---|---|---|---|
| RED | `a08364a` test: add reproducer for depth_validity | `.venv/Scripts/python.exe test_geometry.py` | `ImportError: cannot import name 'depth_validity' from 'pipeline'`. All earlier asserts passed before reaching the new block, so the failure is the missing implementation |
| GREEN | `e5fc7f6` feat: depth_validity mask (geometry v5) | same command | `geometry OK 1.4998 0.859` |
| Refactor | — | — | Skipped: the new function is 13 statements with no duplication |
| Coverage tests | `22377c2` test: camera/scale evidence unit tests and sample1 E2E | unit + `test_pipeline_e2e.py` under coverage | `e2e OK 0.9872 5 objects`; coverage 98% |

The camera/scale unit tests in `22377c2` cover existing behaviour, including the `--focal35` path added earlier without a test. They passed on first run, so they have no RED stage.

## Test specification
| # | What is guaranteed | Test | Type | Result |
|---|---|---|---|---|
| 1 | NaN and ≤0 depth pixels are invalid | `test_geometry.py` depth_validity block | unit | PASS |
| 2 | Pixels at a depth step (2 m → 3 m) are invalid on both sides | same | unit | PASS |
| 3 | A smooth slope (0.1 %/px) stays valid | same | unit | PASS |
| 4 | Points more than 5 cm below the floor are invalid; neighbours stay valid | same | unit | PASS |
| 5 | Without a floor, the below-floor rule is skipped (not guessed) | same | unit | PASS |
| 6 | Reason counts match the constructed scene (nonfinite 2, below_floor 100) | same | unit | PASS |
| 7 | EXIF focal → `exif_35mm`; `--focal35` → `assumed_35mm`, `assumed: true`; neither → stop | camera block | unit | PASS |
| 8 | Scale evidence records reference error; camera height 2.4 m fails the sanity check | camera block | unit | PASS |
| 9 | sample1 end to end: all files match the image size, table calibrated to 0.80 m, no chair duplicate of the table, backrest linked to 2 seats, one hidden seat with `usable_for_contact: false`, grid / npz / validity counts match the JSON | `test_pipeline_e2e.py` | E2E (real models) | PASS |

## Real-image check
- sample1: valid 98.72 % (edge 3673 px, below_floor 6423 px). The below-floor pixels sit around the gold pedestal, matching the reflective-surface weakness noted in `주의.md`.
- manychairs: valid 96.10 % (edge 36986 px along chair outlines, below_floor 3965 px).

## Coverage and known gaps
- `coverage run` over `test_geometry.py` + `test_pipeline_e2e.py`, `--include=pipeline.py`: **98 %** (456 statements, 9 missed). Unit tests alone: 72 %; the rest is model loading and `main`, covered only by the E2E.
- Missed lines are failure paths: no floor found (`build_3d` else branch, camera-frame `coordinate_contract`), no detections, bad `--ref` target, removing seats on walls, the "label not detected" print.
- **Real gap:** no photo without a visible floor has been run end to end. That path would skip world coordinates, surfaces, observation and obstacles.
- **Known limit (by design):** a glossy surface whose wrong depth still lands above the floor, such as the gold pedestal itself, is not detected. The code carries a `ponytail` note: add a reason when a reflection model is available.
- The E2E takes 1–2 min on CPU and rewrites `out/sample1`.
