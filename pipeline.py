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

def intrinsics_from_exif(exif, w, h, fallback_f35=None):
    """35mm 환산 초점거리로 fx 계산. 세운(transpose 후) 이미지 크기 w, h 기준.
    EXIF에 없으면 fallback_f35(--focal35) 사용 → camera_source.intrinsics = assumed_35mm"""
    f35 = exif.get_ifd(0x8769).get(0xA405) or fallback_f35  # FocalLengthIn35mmFilm
    if not f35:
        raise SystemExit("EXIF에 35mm 환산 초점거리가 없음 → 주의.md 2번 참고 (테스트용이면 --focal35 26)")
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


SEAT_CLEAR_M = (0.15, 1.0)    # 앉을 공간: 좌석 면 위 이 높이 구간이 비어 있어야 함
SEAT_BLOCKED_MAX = 0.05       # 그 구간에 있는 점이 좌석 넓이의 이 비율을 넘으면 '위가 막힘' (선반, 테이블 밑 의자)
MIN_GEOM_SEAT_PX = 1000       # 라벨 없는 좌석의 최소 픽셀 수 (768x1024 기준. 선반 가장자리 조각 제외)


def blocked_above(st, mask, pw):
    """좌석 가운데(가장자리·등받이 뺀 20~80% 구역) 위 SEAT_CLEAR_M 높이에 있는 점 수 / 좌석 픽셀 수."""
    p = pw[mask]
    (x0, z0), (x1, z1) = np.percentile(p[:, [0, 2]], [20, 80], axis=0)
    h, y = st["height_m"], pw[..., 1]
    over = ((pw[..., 0] >= x0) & (pw[..., 0] <= x1) & (pw[..., 2] >= z0) & (pw[..., 2] <= z1)
            & (y > h + SEAT_CLEAR_M[0]) & (y < h + SEAT_CLEAR_M[1]))
    return over.sum() / mask.sum()


def link_seats(seats, cand, label_map, objects, pw, min_geom_px=MIN_GEOM_SEAT_PX):
    """좌석 후보 → 올라앉은 물체 연결 → (남은 seats, 새 cand, 제외 목록[id·reason]).
    제외: 벽·바닥 위(벽 아래쪽 깊이 휨 오탐) / 위가 막힘 / 라벨 없는데 너무 작음.
    탐지 안 된 곳(라벨 0) 위는 3D 형태만으로 인정(evidence geometry_only) → 라벨 목록에 없는 의자도 좌석.
    ponytail: 라벨 없는 좌석은 물체가 없어 등받이 연결·가려진 좌석 추정 대상 아님. 이름 없는 물체 분할(SAM 자동)을 붙이면 해결"""
    names = {o["id"]: o["label"] for o in objects}
    cand, out, rejected = cand.copy(), [], []
    for st in seats:
        m = cand == st["id"]
        ids, cnt = np.unique(label_map[m], return_counts=True)
        top = int(ids[cnt.argmax()])
        blocked = blocked_above(st, m, pw)
        reason = ("on_background" if names.get(top) in BACKGROUND_LABELS else
                  "blocked_above" if blocked > SEAT_BLOCKED_MAX else
                  "too_small_without_label" if not top and m.sum() < min_geom_px else None)
        if reason:
            cand[m] = 0
            rejected.append({"id": st["id"], "reason": reason, "pixel_area": int(m.sum()),
                             "blocked_above_ratio": round(float(blocked), 3)})
            continue
        out.append({**st, "object_id": top or None, "on_object": names.get(top),
                    "evidence": "detected_object" if top else "geometry_only",
                    "blocked_above_ratio": round(float(blocked), 3)})
    return out, cand, rejected


def pixel_normals(pw):
    """월드 좌표 점 (H,W,3) → 픽셀별 면 법선 (H,W,3). 부호는 정하지 않음."""
    from scipy import ndimage
    ps = ndimage.uniform_filter(pw, size=(SMOOTH_PX, SMOOTH_PX, 1))  # 픽셀 단위 깊이 잡음 평균
    du, dv = np.gradient(ps, axis=1), np.gradient(ps, axis=0)
    n = np.cross(du, dv)
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)


def surface_candidates(pw):
    """월드 좌표 점 (H,W,3) → 후보 지도(0 없음, 1 바닥, 2.. 좌석 번호+1)와 좌석 목록."""
    from scipy import ndimage
    n = pixel_normals(pw)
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


DET_THRESHOLD = 0.3    # 물체 탐지 점수 하한
NMS_IOU = 0.5          # 같은 라벨 박스끼리 이 이상 겹치면 같은 물체로 보고 낮은 점수 제거
CROSS_LABEL_IOU = 0.8  # 다른 라벨끼리는 거의 같은 박스일 때만 같은 물체로 봄 (의자 옆 테이블처럼 일부 겹침은 유지)
MAX_PER_LABEL = 10     # 라벨당 최대 인스턴스 수 (masks.png가 uint8이라 전체 255개 한도)
OBSTACLE_STRIDE_PX = 4  # 장애물 점군 샘플 간격 (768x1024 기준 약 5만 점)
MIN_BOX_POINTS = 200   # 3D 상자를 만들 최소 보이는 픽셀 수
LEAK_KEEP_MIN_RATIO = 0.1  # 바닥 높이 픽셀을 뺀 뒤 원래 마스크의 이 비율 미만만 남으면 바닥을 잘못 잡은 탐지로 보고 제외
BOX_PCT = (2, 98)      # 상자 가로·앞뒤 범위 백분위 (5~95는 모서리가 깎여 회전각 오차 7°, 2~98은 3° 이내)
YAW_MIN_AREA_GAIN = 0.9  # 최소 면적이 최대 면적의 이 비율 미만이어야 회전각을 신뢰
CAM_HEIGHT_RANGE_M = (1.0, 2.0)  # 손으로 든 폰 높이 상식 범위 (배율 이상 감지용)


def nms(boxes, scores, iou=NMS_IOU):
    """박스 (N,4 xyxy) → 남길 인덱스 (점수 높은 순)."""
    keep = []
    for i in np.argsort(-scores):
        x0 = np.maximum(boxes[i, 0], boxes[keep, 0]); y0 = np.maximum(boxes[i, 1], boxes[keep, 1])
        x1 = np.minimum(boxes[i, 2], boxes[keep, 2]); y1 = np.minimum(boxes[i, 3], boxes[keep, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        if not keep or (inter / (area(boxes[i]) + area(boxes[keep]) - inter + 1e-9)).max() < iou:
            keep.append(int(i))
    return keep


def dedupe_labels(found):
    """[(label, box, score)] → 다른 라벨이 같은 물체를 잡은 경우(박스 IoU ≥ CROSS_LABEL_IOU) 점수 높은 것만.
    벽·바닥은 물체와 박스가 겹치는 게 정상이라 대상 아님."""
    fg = [i for i, f in enumerate(found) if f[0] not in BACKGROUND_LABELS]
    boxes = np.array([found[i][1] for i in fg], float).reshape(-1, 4)
    keep = {fg[k] for k in nms(boxes, np.array([found[i][2] for i in fg]), CROSS_LABEL_IOU)}
    return [f for i, f in enumerate(found) if i in keep or f[0] in BACKGROUND_LABELS]


def assign_pixels(objs, depth):
    """겹친 마스크 픽셀의 주인 정하기 → (남길 물체, label_map uint8, 값 = 순서+1).
    배경(벽·바닥)을 넓은 것부터 먼저, 물체는 먼 것부터(마스크 깊이 중앙값) 칠해서 겹친 곳은 앞 물체가 차지.
    거리가 같으면 점수 높은 쪽이 나중(위). 칠한 뒤 원래 마스크의 LEAK_KEEP_MIN_RATIO 미만만 보이면 중복 탐지로 제외."""
    def order(o):
        bg = o["label"] in BACKGROUND_LABELS
        return (not bg, -float(o["mask"].sum()) if bg else -float(np.median(depth[o["mask"]])), o["score"])

    def paint(objs):
        lm = np.zeros(depth.shape, np.uint8)
        for i, o in enumerate(objs, 1):
            lm[o["mask"]] = i
        return lm

    objs = sorted(objs, key=order)[:255]
    lm = paint(objs)
    vis = np.bincount(lm.ravel(), minlength=len(objs) + 1)
    dup = {i for i, o in enumerate(objs, 1) if o["label"] not in BACKGROUND_LABELS
           and vis[i] < max(MIN_BOX_POINTS, LEAK_KEEP_MIN_RATIO * o["mask"].sum())}
    if not dup:
        return objs, lm
    print(f"  다른 물체에 거의 다 가려진 중복 탐지 제외: {[objs[i - 1]['label'] for i in sorted(dup)]}")
    objs = [o for i, o in enumerate(objs, 1) if i not in dup]
    return objs, paint(objs)


def fit_box(p):
    """보이는 표면 점 (N,3 월드) → 바닥에 선 3D 상자. 회전은 Y축(수직)만.
    ponytail: 뒷면은 안 보이므로 앞뒤 폭은 보이는 표면 범위까지만. 형상 보완 모델이 생기면 교체"""
    y_lo, y_hi = np.percentile(p[:, 1], [2, 98])
    xz = p[:, [0, 2]]
    c = np.median(xz, 0)
    # 바닥 면적이 가장 작은 회전각 (1° 간격). 주축(PCA)은 정사각형이면 방향이 임의로 나와서 사용 안 함
    best, worst = None, 0.0
    for deg in range(180):
        ax = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        perp = np.array([-ax[1], ax[0]])
        d = (xz - c) @ np.stack([ax, perp]).T
        (a0, a1), (b0, b1) = np.percentile(d, BOX_PCT, axis=0).T
        worst = max(worst, (a1 - a0) * (b1 - b0))
        if best is None or (a1 - a0) * (b1 - b0) < best[0] - 1e-9:
            best = ((a1 - a0) * (b1 - b0), ax, perp, a0, a1, b0, b1)
    area, ax, perp, a0, a1, b0, b1 = best
    yaw_reliable = bool(area < YAW_MIN_AREA_GAIN * worst)  # 원형·정사각형은 각도가 바뀌어도 면적이 비슷 → 각도 의미 없음
    on_floor = y_lo > FLOOR_TOL_M  # 아래쪽이 안 보이면 바닥까지 내려간다고 가정
    bottom = 0.0 if on_floor else y_lo
    corners = []
    for a in (a0, a1):
        for b in (b0, b1):
            x, z = c + ax * a + perp * b
            corners += [[x, bottom, z], [x, y_hi, z]]
    mid = c + ax * (a0 + a1) / 2 + perp * (b0 + b1) / 2
    return {"center_world": [round(float(mid[0]), 3), round(float(bottom + y_hi) / 2, 3), round(float(mid[1]), 3)],
            "size_m": [round(float(a1 - a0), 3), round(float(b1 - b0), 3), round(float(y_hi - bottom), 3)],
            "yaw_deg": round(float(np.degrees(np.arctan2(ax[1], ax[0]))), 1),
            "yaw_def": "상자 첫 축이 월드 +X에서 +Z 쪽으로 돌아간 각",
            "yaw_reliable": yaw_reliable,
            "corners_world": np.round(corners, 3).tolist(),
            "y_observed_m": [round(float(y_lo), 3), round(float(y_hi), 3)],
            "evidence": {"top_and_visible_sides": "observed",
                         "bottom_to_floor": "inferred" if on_floor else "observed",
                         "back_extent": "unobserved"}}


def obstacle_cloud(pw, label_map, floor_ids, stride=OBSTACLE_STRIDE_PX):
    """월드 점 (H,W,3) → 바닥 위 관측 표면 점군. 같은 인덱스 = 같은 관측점."""
    v, u = np.mgrid[0:pw.shape[0]:stride, 0:pw.shape[1]:stride]
    p, ids = pw[v, u], label_map[v, u].astype(np.int32)
    ok = np.isfinite(p).all(-1) & (p[..., 1] > FLOOR_TOL_M) & ~np.isin(ids, list(floor_ids))
    return p[ok].astype(np.float32), ids[ok], np.stack([u, v], -1)[ok].astype(np.int32)


# 벽·등받이·좌석 면 (⑤) 기준값
VERTICAL_TILT_DEG = 30        # 벽·등받이 픽셀: 면이 수직에서 이 각도 이내 (등받이는 뒤로 10~25° 눕는 경우 많음)
BACKREST_ABOVE_SEAT_M = 0.05  # 등받이: 같은 물체 좌석 면보다 이만큼 위 픽셀만
MIN_SURFACE_PX = 500          # 면을 만들 최소 픽셀 수
MIN_SURFACE_SIZE_M = 0.15     # 가로·세로 둘 다 이 이상이어야 면으로 인정 (테이블 모서리 등 제외)
SURFACE_PCT = (2, 98)         # 면 경계 백분위
SURFACE_USE = {"wall": ["collision", "lean"], "backrest": ["collision", "lean"], "seat": ["sit"]}


def fit_surface(p, cam_pos):
    """면 점 (N,3 월드) → 평면 법선 + 보이는 범위의 사각 경계.
    법선은 카메라 쪽(빈 공간 쪽). 세운 면은 가로축 수평·세로축 위, 누운 면은 가로축 = 월드 X.
    ponytail: 경계는 면 축에 맞춘 사각형. 비스듬한 좌석·곡면 등받이는 넉넉하게 잡힘, 필요하면 윤곽 다각형으로"""
    n, d, ratio = fit_floor(p)  # 이름은 floor지만 일반 RANSAC 평면 맞춤
    inl = p[np.abs(p @ n + d) < 0.02]
    c = np.median(inl, 0)
    if n @ (cam_pos - c) < 0:
        n = -n
    up = np.array([0.0, 1.0, 0.0])
    u = np.cross(n, up) if abs(n[1]) < np.cos(np.radians(45)) else np.array([1.0, 0, 0]) - n[0] * n
    u /= np.linalg.norm(u)
    v = np.cross(u, n)
    c = c - (c - inl.mean(0)) @ n * n  # 면 위로 투영
    (a0, a1), (b0, b1) = np.percentile((inl - c) @ np.stack([u, v]).T, SURFACE_PCT, axis=0).T
    corners = [c + u * a + v * b for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]
    return {"normal_world": np.round(n, 4).tolist(),
            "center_world": np.round(c + u * (a0 + a1) / 2 + v * (b0 + b1) / 2, 3).tolist(),
            "boundary_world": np.round(corners, 3).tolist(),
            "axes_world": {"u": np.round(u, 4).tolist(), "v": np.round(v, 4).tolist()},
            "size_m": [round(float(a1 - a0), 3), round(float(b1 - b0), 3)],
            "tilt_from_vertical_deg": round(float(np.degrees(np.arcsin(min(abs(n[1]), 1.0)))), 1),
            "inlier_ratio": round(ratio, 3), "point_count": int(len(p))}


def build_surfaces(pw, label_map, objects, seats, cand, cam_pos):
    """벽(wall 라벨의 수직 픽셀) · 등받이(좌석이 있는 물체에서 좌석보다 위의 수직 픽셀) · 좌석 면 목록."""
    vertical = np.abs(pixel_normals(pw)[..., 1]) < np.sin(np.radians(VERTICAL_TILT_DEG))
    out = []

    def add(sid, kind, mask, **link):
        if mask.sum() < MIN_SURFACE_PX:
            return
        s = fit_surface(pw[mask], cam_pos)
        if min(s["size_m"]) < MIN_SURFACE_SIZE_M:
            return
        out.append({"id": sid, "kind": kind, **link, **s, "use": SURFACE_USE[kind],
                    "evidence": {"plane": "observed", "boundary": "visible_extent"}})

    for o in objects:
        vis = label_map == o["id"]
        if o["label"] == "wall":
            add(f"wall_{o['id']}", "wall", vis & vertical, object_id=o["id"])
        on = [s for s in seats if s["object_id"] == o["id"]]
        if on and o["label"] not in BACKGROUND_LABELS:
            above = pw[..., 1] > max(s["height_m"] for s in on) + BACKREST_ABOVE_SEAT_M
            add(f"backrest_{o['id']}", "backrest", vis & vertical & above,
                object_id=o["id"], seat_ids=[s["id"] for s in on])
    for s in seats:
        add(f"seat_{s['id']}", "seat", cand == s["id"], object_id=s["object_id"], seat_id=s["id"])
    return out


# 가려진 공간 (④): 관측 / 미관측 / 추정 구분
VIS_TOL_M, VIS_TOL_REL = 0.05, 0.03  # 깊이 일치 허용오차: max(5cm, 거리의 3%)
VIS = {"outside": 0, "observed": 1, "occluded": 2, "seen_past": 3}
GRID_CELL_M = 0.05      # 바닥 관측 격자 한 칸
BODY_HEIGHT_M = 1.8     # 격자의 '막힘' 판정에 쓰는 장애물 높이 상한 (서 있는 캐릭터 키)
SEAT_JOIN_DH_M = 0.06   # 같은 물체의 두 좌석 높이 차가 이 이하면 가려진 구간으로 이어졌다고 가정
INFER_MAX_SEEN_PAST = 0.1  # 가정 구간에서 '너머가 보이는' 점 비율이 이보다 크면 비어 있다고 보고 가정 폐기


def classify_points(p, depth, K, R, t):
    """월드 점 (N,3) → 관측 상태 (N,) uint8 [VIS 값] + 대응 픽셀 (N,2 uv).
    점을 사진에 투영해 그 픽셀 깊이(카메라 Z)와 비교: 같으면 observed, 더 가까운 게 있으면 occluded,
    더 멀리까지 보이면 seen_past(그 점은 비어 있음), 화면 밖·카메라 뒤면 outside."""
    pc = (p - t) @ R  # = R.T @ (p - t)
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = np.floor(K["fx"] * pc[:, 0] / z + K["cx"]), np.floor(K["fy"] * pc[:, 1] / z + K["cy"])
    h, w = depth.shape
    ok = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ui, vi = np.where(ok, u, 0).astype(int), np.where(ok, v, 0).astype(int)
    dz = depth[vi, ui] - z
    tol = np.maximum(VIS_TOL_M, VIS_TOL_REL * z)
    state = np.select([~ok, np.abs(dz) <= tol, dz < 0], [VIS["outside"], VIS["observed"], VIS["occluded"]],
                      VIS["seen_past"])
    return state.astype(np.uint8), np.stack([ui, vi], -1)


def observation_grid(depth, K, R, t, obstacle_pts, x_range, z_range):
    """바닥(Y=0) 위 XZ 격자 → 0 미관측, 1 바닥 보임(비어 있음), 2 장애물 점 있음.
    [i, j] 칸 중심 = (x_range[0] + (j+0.5)·cell, z_range[0] + (i+0.5)·cell)."""
    xs = np.arange(x_range[0], x_range[1], GRID_CELL_M) + GRID_CELL_M / 2
    zs = np.arange(z_range[0], z_range[1], GRID_CELL_M) + GRID_CELL_M / 2
    X, Z = np.meshgrid(xs, zs)
    st, _ = classify_points(np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], -1), depth, K, R, t)
    grid = (st.reshape(X.shape) == VIS["observed"]).astype(np.uint8)
    q = obstacle_pts[obstacle_pts[:, 1] <= BODY_HEIGHT_M]
    j = np.floor((q[:, 0] - x_range[0]) / GRID_CELL_M).astype(int)
    i = np.floor((q[:, 2] - z_range[0]) / GRID_CELL_M).astype(int)
    keep = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
    grid[i[keep], j[keep]] = 2
    return grid


def infer_hidden_seats(surfaces, depth, K, R, t, label_map):
    """같은 물체의 같은 높이 좌석 두 개 사이가 가려져 있으면 이어진 좌석으로 '추정'.
    ponytail: 좌석이 월드 X 방향으로 늘어서 있다고 가정. 꺾인 벤치(L자)는 놓침, 필요하면 면 u축 기준으로"""
    out, by_obj = [], {}
    for s in surfaces:
        if s["kind"] == "seat" and s["object_id"] is not None:  # 물체 없는 좌석끼리는 같은 물체로 보지 않음
            by_obj.setdefault(s["object_id"], []).append(s)
    for oid, ss in by_obj.items():
        ss = sorted(ss, key=lambda s: s["center_world"][0])
        for a, b in zip(ss, ss[1:]):
            ba, bb = np.array(a["boundary_world"]), np.array(b["boundary_world"])
            x0, x1 = ba[:, 0].max(), bb[:, 0].min()
            z0, z1 = max(ba[:, 2].min(), bb[:, 2].min()), min(ba[:, 2].max(), bb[:, 2].max())
            dh = abs(a["center_world"][1] - b["center_world"][1])
            if x1 - x0 < GRID_CELL_M or z1 - z0 < GRID_CELL_M or dh > SEAT_JOIN_DH_M:
                continue
            y = (a["center_world"][1] + b["center_world"][1]) / 2
            X, Z = np.meshgrid(np.arange(x0, x1, GRID_CELL_M), np.arange(z0, z1, GRID_CELL_M))
            st, pix = classify_points(np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], -1), depth, K, R, t)
            frac = {k: round(float((st == v).mean()), 3) for k, v in VIS.items()}
            if frac["seen_past"] > INFER_MAX_SEEN_PAST:
                continue
            occ = label_map[pix[st == VIS["occluded"], 1], pix[st == VIS["occluded"], 0]]
            corners = [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]]
            out.append({"id": f"hidden_seat_{a['seat_id']}_{b['seat_id']}", "kind": "seat", "object_id": oid,
                        "normal_world": [0.0, 1.0, 0.0],
                        "center_world": np.round([(x0 + x1) / 2, y, (z0 + z1) / 2], 3).tolist(),
                        "boundary_world": np.round(corners, 3).tolist(),
                        "size_m": [round(float(x1 - x0), 3), round(float(z1 - z0), 3)],
                        "evidence": "inferred", "reason": "gap_between_seats_same_object_same_height",
                        "support": {"seat_ids": [a["seat_id"], b["seat_id"]], "height_diff_m": round(dh, 3),
                                    "visibility": frac,
                                    "occluded_by_object_id": int(np.bincount(occ).argmax()) if occ.size else None},
                        "usable_for_contact": False})
    return out


# 깊이 신뢰 영역 (회의 제안 depth_validity)
EDGE_REL = 0.05       # 이웃 픽셀과 깊이 차가 거리의 5% 넘으면 경계에서 튀는 점(앞뒤 물체 사이에 떠 있는 깊이)
BELOW_FLOOR_M = 0.05  # 바닥보다 이만큼 넘게 아래면 불가능한 깊이 (반사면이 비친 장면을 잡은 경우가 대표적)


def depth_validity(depth, pw=None):
    """깊이 (H,W) [+ 월드 점 (H,W,3)] → 신뢰 가능 여부 (H,W bool), 이유별 무효 픽셀 수(겹칠 수 있음).
    ponytail: 광택면 자체는 깊이만으로 못 잡음(금색 받침처럼 바닥 위에 그럴듯하게 나오면 통과). 반사 검출 모델이 생기면 이유 추가"""
    nonfinite = ~np.isfinite(depth) | (depth <= 0)
    d = np.where(nonfinite, np.nan, depth)
    with np.errstate(invalid="ignore", divide="ignore"):
        gy, gx = np.gradient(d)
        edge = np.nan_to_num(np.maximum(np.abs(gx), np.abs(gy)) / d, nan=0.0) > EDGE_REL
    reasons = {"nonfinite": nonfinite, "edge": edge & ~nonfinite}
    if pw is not None:
        reasons["below_floor"] = (pw[..., 1] < -BELOW_FLOOR_M) & ~nonfinite
    valid = ~np.any(list(reasons.values()), axis=0)
    return valid, {k: int(v.sum()) for k, v in reasons.items()}


# ---------- 모델 ----------

def detect_and_segment(img, labels):
    import torch
    from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                              SamModel, SamProcessor)
    proc = AutoProcessor.from_pretrained(DET_MODEL)
    det = AutoModelForZeroShotObjectDetection.from_pretrained(DET_MODEL)
    # 라벨마다 따로 탐지: 한 문장에 묶으면 비슷한 이름끼리 경쟁해서 묻힘 (sofa가 wall에 먹힌 사례)
    # 같은 라벨의 박스는 전부 남기고 겹치는 것만 NMS로 제거 → 같은 종류 물체 여러 개 유지
    found = []  # (label, box, score)
    for label in labels:
        inputs = proc(images=img, text=label + ".", return_tensors="pt")
        with torch.no_grad():
            out = det(**inputs)
        r = proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=DET_THRESHOLD, text_threshold=0.25,
            target_sizes=[img.size[::-1]])[0]
        boxes, scores = r["boxes"].numpy(), r["scores"].numpy()
        keep = nms(boxes, scores)[:MAX_PER_LABEL]
        if not keep:
            print(f"  '{label}' 탐지 안 됨")
        found += [(label, boxes[i].tolist(), float(scores[i])) for i in keep]
    if not found:
        raise SystemExit(f"탐지된 물체 없음 (labels={labels})")
    dup = len(found)
    found = dedupe_labels(found)
    if dup > len(found):
        print(f"  다른 라벨 중복 박스 {dup - len(found)}개 제외")

    sp = SamProcessor.from_pretrained(SAM_MODEL)
    sam = SamModel.from_pretrained(SAM_MODEL)
    sin = sp(img, input_boxes=[[f[1] for f in found]], return_tensors="pt")
    # 후보 마스크 3개 중 SAM 자체 품질 점수(iou_scores)가 가장 높은 것.
    # 단일 출력은 바닥이 넓게 보이는 박스에서 의자 대신 바닥을 고른 사례 있음 (manychairs 0.51 의자)
    with torch.no_grad():
        sout = sam(**sin, multimask_output=True)
    cands = sp.image_processor.post_process_masks(
        sout.pred_masks, sin["original_sizes"], sin["reshaped_input_sizes"])[0].numpy()  # (N, 3, H, W)
    best = sout.iou_scores[0].argmax(-1).numpy()
    masks = cands[np.arange(len(cands)), best]
    return [{"label": lb, "score": sc, "box": bx, "mask": m}
            for (lb, bx, sc), m in zip(found, masks)]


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
    floors = [o["mask"] for o in objs if o["label"] == FLOOR_LABEL]
    fm = np.any(floors, axis=0) if floors else np.zeros((h, w), bool)  # 바닥 인스턴스 여러 개 → 합침
    plane = None
    if fm.sum() > 100:
        # 다른 물체에 덮인 픽셀은 바닥 후보에서 제외
        for o in objs:
            if o["label"] != FLOOR_LABEL:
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
        # 물체 마스크가 바닥으로 번진 픽셀은 바닥 (SAM이 의자 다리 사이 바닥을 같이 잡는 경우)
        on_floor = (pts @ R.T + t)[..., 1] <= FLOOR_TOL_M
        def floor_leak(o, kept):  # 남은 픽셀이 너무 적거나 원래 마스크 대부분이 바닥이었음
            return kept.sum() < max(MIN_BOX_POINTS, LEAK_KEEP_MIN_RATIO * o["mask"].sum())
        keep = []
        for o in objs:
            if o["label"] in BACKGROUND_LABELS:
                keep.append(o)
            elif floor_leak(o, o["mask"] & ~on_floor):
                print(f"  바닥뿐인 탐지 제외: {o['label']} (점수 {o['score']:.2f})")
            else:
                keep.append({**o, "mask": o["mask"] & ~on_floor})
        objs = keep
    else:
        print("  바닥 마스크 없음 → 월드 좌표 생략")

    objs, label_map = assign_pixels(objs, depth)
    objects = []
    for i, o in enumerate(objs, 1):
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

    # 가려짐 순서: 카메라에서 가까운 물체가 0 (렌더 시 픽셀 단위 가림은 depth.npy와 Z 비교)
    for rank, o in enumerate(sorted(objects, key=lambda o: o["center_3d_cam"][2])):
        o["occlusion_layer"] = rank
    if plane is not None:  # 3D 상자: 겹친 부분 중복 없이 보이는 픽셀만 사용
        for o in objects:
            vis = label_map == o["id"]
            if o["label"] in BACKGROUND_LABELS or vis.sum() < MIN_BOX_POINTS:
                continue
            o["box_3d"] = fit_box(pts[vis] @ R.T + t)
    return plane, objects, label_map


# ---------- 근거 기록 (화각·배율·좌표) ----------

EXIF_ROTATION_CW = {1: 0, 3: 180, 6: 90, 8: 270}  # Orientation 태그 → 세울 때 시계방향 회전


def camera_source(exif, K_full, full_size, s):
    o = int(exif.get(0x0112, 1))
    from_exif = bool(exif.get_ifd(0x8769).get(0xA405))
    return {"intrinsics": "exif_35mm" if from_exif else "assumed_35mm", "assumed": not from_exif,
            "focal_35mm": K_full["focal_35mm"],
            "formula": "fx = focal_35mm / 36 * 긴 변 px (세운 원본 기준) * scale",
            "exif_orientation": o, "rotation_cw_deg": EXIF_ROTATION_CW.get(o),
            "mirrored": o in (2, 4, 5, 7), "crop_xywh": None,
            "original_size": list(full_size),
            "resized_to": [round(full_size[0] * s), round(full_size[1] * s)], "scale": round(s, 6)}


def scale_evidence(calib, plane):
    ref = None
    if calib:
        label, m = (x.strip() for x in calib["ref"].split("="))
        ref = {"label": label, "measured_m": float(m), "estimated_m": calib["before_m"],
               "relative_error": round(calib["before_m"] / float(m) - 1, 4),
               "depth_scale": calib["depth_scale"]}
    sanity = None
    if plane:
        hgt = plane["camera_height_m"]
        sanity = {"camera_height_m": hgt, "plausible_range_m": list(CAM_HEIGHT_RANGE_M),
                  "ok": CAM_HEIGHT_RANGE_M[0] <= hgt <= CAM_HEIGHT_RANGE_M[1]}
    return {"method": "metric_model+reference" if calib else "metric_model",
            "model": DEPTH_MODEL, "calibrated": calib is not None, "reference": ref,
            "uncertainty_m": None, "uncertainty_note": "실측 기준 1개로는 오차 범위 추정 불가",
            "sanity": sanity}


def coordinate_contract(plane, w, h):
    if plane is None:
        return {"frame": "camera", "unit": "m", "axes": ["right", "down", "forward"],
                "handedness": "right", "image_size": [w, h]}
    det = np.linalg.det(np.array(plane["cam_to_world"]["R"]))
    return {"frame": "geometry_world", "unit": "m", "axes": ["right", "up", "forward"],
            "handedness": "left" if det < 0 else "right",
            "origin": "카메라 바로 아래 바닥", "image_size": [w, h],
            "cam_to_world_ref": "ground_plane.cam_to_world",
            "note": "Blender·VRM(glTF)은 오른손 좌표계 → 축 하나 반전 필요"}


# ---------- 실행 ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--labels", default="table,floor,wall,sofa,chair")
    ap.add_argument("--ref", help='실측 높이로 깊이 배율 보정. 예: --ref "table=0.80"')
    ap.add_argument("--focal35", type=float, help="EXIF 없는 사진용 35mm 환산 초점거리 가정값 (폰 메인 카메라 약 24~26)")
    args = ap.parse_args()
    labels = [s.strip() for s in args.labels.split(",") if s.strip()]

    src = Image.open(args.image)
    exif = src.getexif()
    img = ImageOps.exif_transpose(src).convert("RGB")  # 회전 먼저 (주의.md 1번)
    K_full = intrinsics_from_exif(exif, *img.size, fallback_f35=args.focal35)
    full_size = img.size
    s = WORK_LONG_SIDE / max(img.size)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    K = {k: (v * s if k in ("fx", "fy", "cx", "cy") else v) for k, v in K_full.items()}
    w, h = img.size
    out_dir = Path("out") / Path(args.image).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Step 1] 마스크 추출...")
    objs = detect_and_segment(img, labels)  # 칠하는 순서·겹침 처리는 build_3d의 assign_pixels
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

    cand, seats, floor_cand, obstacles, surfaces = np.zeros((h, w), np.uint8), [], None, None, []
    inferred, observation, seats_rejected = [], None, []
    if plane is not None:
        print("[후보] 바닥·좌석 후보...")
        T = plane["cam_to_world"]
        pw = unproject(depth, K) @ np.array(T["R"]).T + np.array(T["t"])
        cand, seats = surface_candidates(pw)
        seats, cand, seats_rejected = link_seats(seats, cand, label_map, objects, pw)
        fm = cand == 1
        floor_cand = {"id": 1, "pixel_area": int(fm.sum()),
                      "x_range_m": np.percentile(pw[fm][:, 0], [5, 95]).round(2).tolist() if fm.any() else None,
                      "z_range_m": np.percentile(pw[fm][:, 2], [5, 95]).round(2).tolist() if fm.any() else None}
        print("[면] 벽·등받이·좌석 평면...")
        surfaces = build_surfaces(pw, label_map, objects, seats, cand, np.array(T["t"]))
        floor_ids = {o["id"] for o in objects if o["label"] == FLOOR_LABEL}
        pts_w, obj_ids, pix = obstacle_cloud(pw, label_map, floor_ids)
        np.savez_compressed(out_dir / "obstacles.npz", points_world=pts_w,
                            object_ids=obj_ids, source_pixels=pix)
        obstacles = {"file": "obstacles.npz", "representation": "point_cloud",
                     "coordinate_frame": "geometry_world", "unit": "m",
                     "source_image": "image.jpg", "source_image_size": [w, h], "pixel_order": "uv",
                     "count": int(len(pts_w)), "sample_stride_px": OBSTACLE_STRIDE_PX,
                     "excludes": [f"높이 {FLOOR_TOL_M}m 이하(바닥·바닥 아래)", "floor 라벨"],
                     "arrays": {"points_world": {"shape": [len(pts_w), 3], "dtype": "float32"},
                                "object_ids": {"shape": [len(pts_w)], "dtype": "int32",
                                               "note": "objects[].id, 0 = 이름 없는 장애물"},
                                "source_pixels": {"shape": [len(pts_w), 2], "dtype": "int32"}},
                     "note": "관측된 표면 점이며 내부 부피 아님. 점 없는 곳을 빈 공간으로 단정 금지"}
        print("[관측] 바닥 관측 격자·가려진 좌석 추정...")
        Rm, tv = np.array(T["R"]), np.array(T["t"])
        x_rng, z_rng = (tuple(np.round(np.percentile(pw[..., k], [1, 99]) / GRID_CELL_M) * GRID_CELL_M)
                        for k in (0, 2))
        grid = observation_grid(depth, K, Rm, tv, pts_w, x_rng, z_rng)
        Image.fromarray(grid).save(out_dir / "observation_grid.png")
        observation = {
            "grid_png": "observation_grid.png", "coordinate_frame": "geometry_world", "plane": "floor Y=0",
            "cell_m": GRID_CELL_M, "x_range_m": [round(float(v), 3) for v in x_rng],
            "z_range_m": [round(float(v), 3) for v in z_rng], "shape_rows_cols": list(grid.shape),
            "cell_center": "[i, j] → x = x0 + (j+0.5)·cell, z = z0 + (i+0.5)·cell (i = Z 방향 행, j = X 방향 열)",
            "values": {"0": "unobserved: 가려짐·화면 밖. 빈 공간으로 단정 금지",
                       "1": "observed_free: 바닥이 직접 보임", "2": f"observed_occupied: 높이 {BODY_HEIGHT_M}m 이하 장애물 점 있음"},
            "counts": {k: int((grid == v).sum()) for k, v in (("unobserved", 0), ("free", 1), ("occupied", 2))},
            "point_rule": {"how": "월드 점 → p_cam = R.T @ (p - t) → 픽셀 u = floor(fx·x/z + cx), v = floor(fy·y/z + cy) "
                                  "→ depth.npy[v, u]와 z 비교",
                           "tolerance_m": f"max({VIS_TOL_M}, {VIS_TOL_REL}·z)",
                           "states": {"observed": "|depth - z| ≤ tol (그 점이 보임)",
                                      "occluded": "depth < z - tol (앞의 다른 물체에 가려짐, 미관측)",
                                      "seen_past": "depth > z + tol (그 점 너머가 보임 → 그 점은 비어 있음)",
                                      "outside": "화면 밖·카메라 뒤 (미관측)"}}}
        inferred = infer_hidden_seats(surfaces, depth, K, Rm, tv, label_map)
    Image.fromarray(cand).save(out_dir / "candidates.png")

    valid, invalid_px = depth_validity(depth, pw if plane is not None else None)
    Image.fromarray(valid.astype(np.uint8) * 255).save(out_dir / "depth_validity.png")
    validity = {"file": "depth_validity.png", "valid_value": 255, "invalid_value": 0,
                "valid_ratio": round(float(valid.mean()), 4), "invalid_reasons_px": invalid_px,
                "rules": {"nonfinite": "깊이 값 없음·0 이하",
                          "edge": f"이웃 픽셀과 깊이 차 > 거리의 {EDGE_REL:.0%} (물체 경계에서 튀는 점)",
                          "below_floor": f"바닥보다 {BELOW_FLOOR_M}m 넘게 아래 (반사 등, 바닥 없으면 생략)"},
                "note": "유효(255)여도 광택면 깊이는 틀릴 수 있음. 이유별 픽셀 수는 겹칠 수 있음"}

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
        "schema_version": "geometry.v5",
        "camera": {k: round(v, 3) for k, v in K.items()},
        "camera_source": camera_source(exif, K_full, full_size, s),
        "scale_evidence": scale_evidence(calib, plane),
        "coordinate_contract": coordinate_contract(plane, w, h),
        "depth": {"kind": "metric",
                  "kind_note": ("미터 단위 절대 거리 (상대 깊이 아님). 실측값으로 배율 보정됨" if calib else
                                "미터 단위 절대 거리 (상대 깊이 아님). AI 추정값 그대로, 실측 보정 안 됨"),
                  "calibrated": calib is not None, "calibration": calib,
                  "meaning": "카메라 정면 방향(z) 거리. 렌즈에서 점까지의 직선거리 아님",
                  "model": DEPTH_MODEL, "unit": "m", "min": round(float(depth.min()), 3),
                  "max": round(float(depth.max()), 3),
                  "files": {"depth.npy": "float32 m", "depth_mm.png": "uint16 mm (값 / 1000 = m)"}},
        "depth_validity": validity,
        "ground_plane": plane,
        "world_frame": "단위 m, 바닥 Y=0, X 오른쪽, Y 위, Z 카메라 앞쪽 (Unity식). 원점 = 카메라 바로 아래 바닥" if plane else None,
        "mask_png": "masks.png 픽셀값 = objects[].id, 0 = 미분류",
        "objects": objects,
        "candidates": {
            "png": "candidates.png 픽셀값: 0 후보 아님, 1 바닥 후보, 2 이상 = seats[].id",
            "rule": {"flat_deg": FLAT_DEG, "floor_tol_m": FLOOR_TOL_M,
                     "seat_height_m": list(SEAT_RANGE_M), "seat_min_size_m": SEAT_MIN_SIZE_M,
                     "seat_clearance_m": list(SEAT_CLEAR_M), "seat_blocked_max_ratio": SEAT_BLOCKED_MAX,
                     "min_px_without_label": MIN_GEOM_SEAT_PX,
                     "evidence": "detected_object = 탐지된 물체 위 / geometry_only = 라벨 없이 3D 형태만으로 인정"},
            "seats_rejected": seats_rejected,
            "floor": floor_cand,
            "seats": seats,
        },
        "surfaces": surfaces,
        "surfaces_note": ("벽·등받이·좌석 평면. normal_world는 빈 공간(카메라) 쪽. boundary_world는 보이는 범위의 "
                          "사각형(u→v 순 4점)이며 가려진 쪽으로 더 이어질 수 있음. id는 placement의 surface_id로 사용"),
        "obstacles": obstacles,
        "observation": observation,
        "inferred_surfaces": inferred,
        "inference_policy": {"usable_for_contact_default": False,
                             "note": "추정 면은 관측 면(surfaces)과 별도. 회의에서 사용 정책 합의 전까지 접촉 목표로 쓰지 않음. "
                                     "confidence 대신 support(높이 차·가림 비율·가린 물체)를 근거로 제공"},
    }
    (out_dir / "spatial_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
