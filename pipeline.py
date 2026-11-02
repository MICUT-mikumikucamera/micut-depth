"""1차 프로토타입: 2D 마스크 + Metric Depth + 핀홀 역투영 + 바닥면(RANSAC).

사용: .venv\\Scripts\\python pipeline.py sample\\sample1.jpg [--labels "table,floor,wall,sofa"] [--ref "table=0.80"]
산출물: out/<사진이름>/ 아래 image.jpg, depth.npy, depth_mm.png, masks.png, check.jpg, spatial_info.json
        (폴더 통째로 전달. 설명은 다음작업자_지침서.docx)
"""
import argparse, json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

WORK_LONG_SIDE = 1024  # 모델 입력 해상도. 원본 24MP는 CPU에서 느리고 모델 내부에서 어차피 줄임
DET_MODEL = "IDEA-Research/grounding-dino-tiny"
SAM_MODEL = "facebook/sam-vit-base"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
FLOOR_LABEL = "floor"


# ---------- 카메라 / 기하 (torch 불필요, test_geometry.py에서 검증) ----------

def intrinsics_from_exif(exif, w, h):
    """35mm 환산 초점거리로 fx 계산. 세운(transpose 후) 이미지 크기 w, h 기준."""
    f35 = exif.get_ifd(0x8769).get(0xA405)  # FocalLengthIn35mmFilm
    if not f35:
        raise SystemExit("EXIF에 35mm 환산 초점거리가 없음 → 주의.md 2번 참고")
    fx = float(f35) / 36.0 * max(w, h)
    return {"fx": fx, "fy": fx, "cx": w / 2.0, "cy": h / 2.0, "focal_35mm": float(f35)}


def unproject(depth, K):
    """깊이(H,W, m) → 카메라 좌표 점 (H,W,3). x 오른쪽, y 아래, z 앞."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    x = (u - K["cx"]) * depth / K["fx"]
    y = (v - K["cy"]) * depth / K["fy"]
    return np.stack([x, y, depth], axis=-1)


def fit_floor(points, iters=500, tol=0.02, seed=0):
    """RANSAC 평면 n·p + d = 0. n은 카메라 쪽을 향하게(d > 0) → d = 카메라 높이(m)."""
    rng = np.random.default_rng(seed)
    best, best_count = None, -1
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        count = int((np.abs(points @ n - n @ a) < tol).sum())
        if count > best_count:
            best, best_count = (n, -n @ a), count
    n, d = best
    # 인라이어로 최소제곱 재추정
    inl = points[np.abs(points @ n + d) < tol]
    centroid = inl.mean(0)
    n = np.linalg.svd(inl - centroid, full_matrices=False)[2][-1]
    d = -n @ centroid
    if d < 0:
        n, d = -n, -d
    return n, float(d), best_count / len(points)


def floor_frame(n, d):
    """카메라 좌표 → 월드 좌표(바닥 Y=0, Y 위쪽). p_world = R @ p_cam + t."""
    y_axis = n  # 바닥 → 카메라 방향 = 위
    x_axis = np.array([1.0, 0, 0]) - n[0] * n  # 카메라 x를 바닥면에 투영
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(y_axis, x_axis)  # 카메라 앞쪽 = +Z (Unity식 왼손 좌표계)
    R = np.stack([x_axis, y_axis, z_axis])
    t = np.array([0.0, d, 0.0])
    return R, t


# 바닥/좌석 후보 기준값 (현장에 맞게 조정하는 손잡이)
FLAT_DEG = 15          # 수평면 판정: 면의 기울기가 이 각도 이내
FLOOR_TOL_M = 0.05     # 바닥 후보: 높이 |Y| 이내
SEAT_RANGE_M = (0.25, 0.90)  # 좌석 후보: 앉을 수 있는 높이 (의자 0.45 ~ 바 스툴·테이블 0.8)
SEAT_MIN_SIZE_M = 0.20       # 좌석 후보: 가로·앞뒤 폭이 둘 다 이 이상
SMOOTH_PX = 11               # 면 기울기 계산 전 평균 범위(px, 768x1024 기준)
BACKGROUND_LABELS = {"wall", "floor"}  # 좌석 후보는 이것 말고 탐지된 사물 위에서만 인정 (벽 아래쪽 깊이 휨 오탐 방지)


def surface_candidates(pw):
    """월드 좌표 점 (H,W,3) → 후보 지도(0 없음, 1 바닥, 2.. 좌석 번호+1)와 좌석 목록."""
    from scipy import ndimage
    ps = ndimage.uniform_filter(pw, size=(SMOOTH_PX, SMOOTH_PX, 1))  # 픽셀 단위 깊이 잡음 평균
    du, dv = np.gradient(ps, axis=1), np.gradient(ps, axis=0)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    flat = np.abs(n[..., 1]) > np.cos(np.radians(FLAT_DEG))
    flat = ndimage.binary_opening(flat, iterations=2, border_value=1)  # 깊이 경계의 잡음 픽셀 제거
    y = pw[..., 1]
    cand = np.zeros(y.shape, np.uint8)
    floor = ndimage.binary_closing(flat & (np.abs(y) < FLOOR_TOL_M), iterations=6, border_value=1)  # 깊이 흔들림으로 생긴 작은 구멍 메움
    cand[floor & (np.abs(y) < 2 * FLOOR_TOL_M)] = 1

    comps, num = ndimage.label(flat & (y > SEAT_RANGE_M[0]) & (y < SEAT_RANGE_M[1]))
    seats = []
    for i in range(1, num + 1):
        m = comps == i
        p = pw[m]
        lo, hi = np.percentile(p, 5, 0), np.percentile(p, 95, 0)
        size_x, size_z = hi[0] - lo[0], hi[2] - lo[2]
        if min(size_x, size_z) < SEAT_MIN_SIZE_M or len(seats) >= 250:
            continue
        seats.append({"id": len(seats) + 2, "height_m": round(float(np.median(p[:, 1])), 3),
                      "center_world": np.median(p, 0).round(3).tolist(),
                      "size_x_m": round(float(size_x), 3), "size_z_m": round(float(size_z), 3),
                      "pixel_area": int(m.sum()), "_mask": m})
    for s in seats:
        cand[s.pop("_mask")] = s["id"]
    return cand, seats


# ---------- 모델 ----------

def detect_and_segment(img, labels):
    import torch
    from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                              SamModel, SamProcessor)
    proc = AutoProcessor.from_pretrained(DET_MODEL)
    det = AutoModelForZeroShotObjectDetection.from_pretrained(DET_MODEL)
    # 라벨마다 따로 탐지: 한 문장에 묶으면 비슷한 이름끼리 경쟁해서 묻힘 (sofa가 wall에 먹힌 사례)
    # ponytail: 라벨당 최고점 박스 1개만 사용. 같은 종류 물체가 여러 개인 장면이면 NMS + 전부 사용으로 확장
    best = {}
    for label in labels:
        inputs = proc(images=img, text=label + ".", return_tensors="pt")
        with torch.no_grad():
            out = det(**inputs)
        r = proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=0.3, text_threshold=0.25,
            target_sizes=[img.size[::-1]])[0]
        if len(r["scores"]):
            i = int(r["scores"].argmax())
            best[label] = (r["boxes"][i].tolist(), float(r["scores"][i]))
        else:
            print(f"  '{label}' 탐지 안 됨")
    if not best:
        raise SystemExit(f"탐지된 물체 없음 (labels={labels})")

    sp = SamProcessor.from_pretrained(SAM_MODEL)
    sam = SamModel.from_pretrained(SAM_MODEL)
    names = list(best)
    sin = sp(img, input_boxes=[[best[k][0] for k in names]], return_tensors="pt")
    with torch.no_grad():
        sout = sam(**sin, multimask_output=False)
    masks = sp.image_processor.post_process_masks(
        sout.pred_masks, sin["original_sizes"], sin["reshaped_input_sizes"])[0][:, 0].numpy()
    return [{"label": k, "score": best[k][1], "box": best[k][0], "mask": m}
            for k, m in zip(names, masks)]


def estimate_depth(img):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL)
    inputs = proc(images=img, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)
    d = proc.post_process_depth_estimation(out, target_sizes=[img.size[::-1]])[0]["predicted_depth"]
    return d.numpy().astype(np.float32)


# ---------- 3단계: 3D 변환 + 바닥면 ----------

def build_3d(depth, K, objs, h, w):
    pts = unproject(depth, K)
    floor = next((o for o in objs if o["label"] == FLOOR_LABEL), None)
    plane = None
    if floor is not None and floor["mask"].sum() > 100:
        # 다른 물체에 덮인 픽셀은 바닥 후보에서 제외
        fm = floor["mask"].copy()
        for o in objs:
            if o is not floor:
                fm &= ~o["mask"]
        n, d, ratio = fit_floor(pts[fm])
        R, t = floor_frame(n, d)
        plane = {"normal_cam": n.round(5).tolist(), "d": round(d, 4),
                 "camera_height_m": round(d, 3), "inlier_ratio": round(ratio, 3),
                 "equation": f"{n[0]:.4f}x + {n[1]:.4f}y + {n[2]:.4f}z + {d:.4f} = 0 (카메라 좌표)"}
        pitch = float(np.degrees(np.arcsin(np.clip(-n[2], -1, 1))))
        plane["camera_pitch_down_deg"] = round(pitch, 1)
        plane["cam_to_world"] = {"R": R.round(6).tolist(), "t": t.round(6).tolist(),
                                 "formula": "p_world = R @ p_cam + t,  p_cam = R.T @ (p_world - t)"}
    else:
        print("  바닥 마스크 없음 → 월드 좌표 생략")

    label_map = np.zeros((h, w), np.uint8)
    objects = []
    for i, o in enumerate(objs, 1):  # objs는 넓은 순 → 물체가 배경 위에 덮어씀
        label_map[o["mask"]] = i
        p = pts[o["mask"]]
        info = {"id": i, "label": o["label"], "score": round(o["score"], 3),
                "bbox_2d": [round(v, 1) for v in o["box"]],
                "mask_area_px": int(o["mask"].sum()),
                "center_3d_cam": np.median(p, 0).round(3).tolist()}
        if plane is not None:
            pw = p @ R.T + t
            info["center_3d_world"] = np.median(pw, 0).round(3).tolist()
            # 물체 높이 (실측 검증용): 상위 2% 점의 바닥 기준 높이
            info["top_height_m"] = round(float(np.percentile(pw[:, 1], 98)), 3)
        objects.append(info)
    return plane, objects, label_map


# ---------- 실행 ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--labels", default="table,floor,wall,sofa")
    ap.add_argument("--ref", help='실측 높이로 깊이 배율 보정. 예: --ref "table=0.80"')
    args = ap.parse_args()
    labels = [s.strip() for s in args.labels.split(",") if s.strip()]

    src = Image.open(args.image)
    exif = src.getexif()
    img = ImageOps.exif_transpose(src).convert("RGB")  # 회전 먼저 (주의.md 1번)
    K_full = intrinsics_from_exif(exif, *img.size)
    s = WORK_LONG_SIDE / max(img.size)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    K = {k: (v * s if k in ("fx", "fy", "cx", "cy") else v) for k, v in K_full.items()}
    w, h = img.size
    out_dir = Path("out") / Path(args.image).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Step 1] 마스크 추출...")
    objs = detect_and_segment(img, labels)
    objs.sort(key=lambda o: -o["mask"].sum())
    print("[Step 2] 깊이 추정...")
    depth = estimate_depth(img)
    print("[Step 3] 3D 변환 + 바닥면...")
    plane, objects, label_map = build_3d(depth, K, objs, h, w)

    calib = None
    if args.ref:
        ref_label, ref_m = (x.strip() for x in args.ref.split("="))
        obj = next((o for o in objects if o["label"] == ref_label), None)
        if obj is None or "top_height_m" not in obj:
            raise SystemExit(f"--ref 대상 '{ref_label}'의 높이를 계산할 수 없음 (물체/바닥 탐지 확인)")
        k = float(ref_m) / obj["top_height_m"]
        print(f"  실측 보정: {ref_label} {obj['top_height_m']}m → {ref_m}m, 깊이 x{k:.4f}")
        calib = {"ref": args.ref, "before_m": obj["top_height_m"], "depth_scale": round(k, 4)}
        depth = depth * k  # 깊이 배율만 틀린 경우 모든 3D 값이 같은 비율로 바뀜
        plane, objects, label_map = build_3d(depth, K, objs, h, w)

    cand, seats, floor_cand = np.zeros((h, w), np.uint8), [], None
    if plane is not None:
        print("[후보] 바닥·좌석 후보...")
        T = plane["cam_to_world"]
        pw = unproject(depth, K) @ np.array(T["R"]).T + np.array(T["t"])
        cand, seats = surface_candidates(pw)
        for st in seats:  # 어느 사물 위인지
            ids, cnt = np.unique(label_map[cand == st["id"]], return_counts=True)
            top = ids[cnt.argmax()]
            st["on_object"] = next((o["label"] for o in objects if o["id"] == top), None)
        for st in [st for st in seats if st["on_object"] in BACKGROUND_LABELS | {None}]:
            cand[cand == st["id"]] = 0
            seats.remove(st)
        fm = cand == 1
        floor_cand = {"id": 1, "pixel_area": int(fm.sum()),
                      "x_range_m": np.percentile(pw[fm][:, 0], [5, 95]).round(2).tolist() if fm.any() else None,
                      "z_range_m": np.percentile(pw[fm][:, 2], [5, 95]).round(2).tolist() if fm.any() else None}
    Image.fromarray(cand).save(out_dir / "candidates.png")

    np.save(out_dir / "depth.npy", depth)
    Image.fromarray(np.clip(depth * 1000, 0, 65535).astype(np.uint16)).save(out_dir / "depth_mm.png")
    Image.fromarray(label_map).save(out_dir / "masks.png")
    img.save(out_dir / "image.jpg", quality=95)  # 깊이·마스크와 같은 크기, EXIF(GPS) 없음
    # 확인용: 왼쪽 마스크 색칠 | 가운데 깊이(가까울수록 밝게) | 오른쪽 후보(초록 바닥, 주황 좌석)
    pal = np.array([[0, 0, 0], [80, 120, 255], [255, 200, 0], [255, 60, 60],
                    [60, 220, 120], [200, 80, 255], [0, 220, 220]], np.uint8)
    over = (np.asarray(img) * 0.5 + pal[label_map % len(pal)] * 0.5).astype(np.uint8)
    vis = ((1 - (depth - depth.min()) / (np.ptp(depth) + 1e-6)) * 255).astype(np.uint8)
    cc = np.asarray(img) * 0.35
    cc[cand == 1] = cc[cand == 1] * 0.3 + np.array([40, 200, 80]) * 0.7
    cc[cand >= 2] = cc[cand >= 2] * 0.3 + np.array([255, 140, 0]) * 0.7
    Image.fromarray(np.hstack([over, np.repeat(vis[..., None], 3, 2), cc.astype(np.uint8)])).save(
        out_dir / "check.jpg", quality=90)

    info = {
        "image": {"file": Path(args.image).name, "width": w, "height": h,
                  "original_size": [round(w / s), round(h / s)], "scale": round(s, 6)},
        "camera": {k: round(v, 3) for k, v in K.items()},
        "depth": {"kind": "metric",
                  "kind_note": ("미터 단위 절대 거리 (상대 깊이 아님). 실측값으로 배율 보정됨" if calib else
                                "미터 단위 절대 거리 (상대 깊이 아님). AI 추정값 그대로, 실측 보정 안 됨"),
                  "calibrated": calib is not None, "calibration": calib,
                  "meaning": "카메라 정면 방향(z) 거리. 렌즈에서 점까지의 직선거리 아님",
                  "model": DEPTH_MODEL, "unit": "m", "min": round(float(depth.min()), 3),
                  "max": round(float(depth.max()), 3),
                  "files": {"depth.npy": "float32 m", "depth_mm.png": "uint16 mm (값 / 1000 = m)"}},
        "ground_plane": plane,
        "world_frame": "단위 m, 바닥 Y=0, X 오른쪽, Y 위, Z 카메라 앞쪽 (Unity식). 원점 = 카메라 바로 아래 바닥" if plane else None,
        "mask_png": "masks.png 픽셀값 = objects[].id, 0 = 미분류",
        "objects": objects,
        "candidates": {
            "png": "candidates.png 픽셀값: 0 후보 아님, 1 바닥 후보, 2 이상 = seats[].id",
            "rule": {"flat_deg": FLAT_DEG, "floor_tol_m": FLOOR_TOL_M,
                     "seat_height_m": list(SEAT_RANGE_M), "seat_min_size_m": SEAT_MIN_SIZE_M},
            "floor": floor_cand,
            "seats": seats,
        },
    }
    (out_dir / "spatial_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
