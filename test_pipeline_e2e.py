"""E2E: 모델까지 실제로 돌려 sample1 산출물과 JSON 규약 검증 (CPU 1~2분). 실행: python test_pipeline_e2e.py"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import pipeline

sys.argv = ["pipeline.py", "sample/sample1.jpg", "--ref", "table=0.80"]
pipeline.main()
out = Path("out/sample1")
d = json.loads((out / "spatial_info.json").read_text(encoding="utf-8"))
w, h = d["image"]["width"], d["image"]["height"]

# 전달 파일이 모두 있고 크기가 분석 이미지와 같음
for f in ("image.jpg", "masks.png", "candidates.png", "depth_validity.png", "depth_mm.png"):
    assert Image.open(out / f).size == (w, h), f
assert np.load(out / "depth.npy").shape == (h, w)
assert d["schema_version"] == "geometry.v5"

# 실측 보정: 기준 물체 높이가 실측값으로 맞춰지고 카메라 높이는 상식 범위
assert d["scale_evidence"]["calibrated"] and abs(next(o for o in d["objects"] if o["label"] == "table")["top_height_m"] - 0.80) < 0.01
assert d["scale_evidence"]["sanity"]["ok"] and d["camera_source"]["intrinsics"] == "exif_35mm"

# 물체 id = masks.png 값, 테이블을 chair로 중복 탐지한 것은 제외됨
ids = {o["id"] for o in d["objects"]}
assert set(np.unique(np.array(Image.open(out / "masks.png")))) - {0} <= ids
assert [o["label"] for o in d["objects"]].count("table") == 1 and "chair" not in [o["label"] for o in d["objects"]]

# 표면·추정: 벤치 등받이가 좌석 2개에 연결되고, 테이블 뒤 가려진 벤치 구간은 접촉 불가 추정으로만
surf = {s["id"]: s for s in d["surfaces"]}
assert any(s["kind"] == "wall" for s in surf.values())
back = next(s for s in surf.values() if s["kind"] == "backrest")
assert len(back["seat_ids"]) == 2 and all(f"seat_{i}" in surf for i in back["seat_ids"])
hid = d["inferred_surfaces"]
assert len(hid) == 1 and hid[0]["usable_for_contact"] is False and hid[0]["support"]["visibility"]["occluded"] > 0.8

# 관측 격자·장애물·깊이 신뢰: 파일과 JSON 개수가 일치
grid = np.array(Image.open(out / "observation_grid.png"))
assert list(grid.shape) == d["observation"]["shape_rows_cols"] and int((grid == 0).sum()) == d["observation"]["counts"]["unobserved"]
npz = np.load(out / "obstacles.npz")
assert len(npz["points_world"]) == len(npz["object_ids"]) == len(npz["source_pixels"]) == d["obstacles"]["count"]
valid = np.array(Image.open(out / "depth_validity.png"))
assert set(np.unique(valid)) <= {0, 255} and abs((valid == 255).mean() - d["depth_validity"]["valid_ratio"]) < 1e-3
assert d["depth_validity"]["valid_ratio"] > 0.9
print("e2e OK", d["depth_validity"]["valid_ratio"], len(d["objects"]), "objects")
