"""역투영 + 바닥면 + 월드 좌표 변환 자체 검증. 실행: python test_geometry.py"""
import numpy as np
from pipeline import unproject, fit_floor, floor_frame

# 카메라 높이 1.5m, 30° 내려다봄. 바닥 위 점들을 카메라 좌표로 만들고 다시 찾아본다.
K = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
cam_h, pitch = 1.5, np.radians(30)
# 월드(Y 위) → 카메라(y 아래, z 앞, 아래로 pitch만큼 숙임)
Rx = np.array([[1, 0, 0],
               [0, -np.cos(pitch), np.sin(pitch)],
               [0, -np.sin(pitch), -np.cos(pitch)]]) @ np.diag([1, 1, -1])
rng = np.random.default_rng(1)
floor_w = np.c_[rng.uniform(-2, 2, 3000), np.zeros(3000), rng.uniform(1, 6, 3000)]
floor_c = (floor_w - [0, cam_h, 0]) @ Rx.T
floor_c = floor_c[floor_c[:, 2] > 0.1]

# 역투영 왕복: 투영 → unproject → 원래 점
u = floor_c[:, 0] / floor_c[:, 2] * K["fx"] + K["cx"] - 0.5
v = floor_c[:, 1] / floor_c[:, 2] * K["fy"] + K["cy"] - 0.5
p = unproject(floor_c[:1, 2].reshape(1, 1), {**K, "cx": K["cx"] - u[0], "cy": K["cy"] - v[0]})
assert np.allclose(p[0, 0], floor_c[0], atol=1e-6), (p[0, 0], floor_c[0])

# 노이즈 + 이상치 섞어서 RANSAC
noisy = floor_c + rng.normal(0, 0.005, floor_c.shape)
outliers = rng.uniform(-2, 2, (500, 3)) + [0, 0, 3]
n, d, ratio = fit_floor(np.r_[noisy, outliers])
assert abs(d - cam_h) < 0.02, d
assert abs(np.degrees(np.arcsin(-n[2])) - 30) < 1, n                  # pipeline의 pitch 계산식
R, t = floor_frame(n, d)
world = noisy @ R.T + t
assert np.abs(world[:, 1]).max() < 0.05, np.abs(world[:, 1]).max()   # 바닥 = Y 0
assert np.allclose((np.zeros(3) @ R.T + t)[1], cam_h, atol=0.02)      # 카메라 높이
# 바닥 위 1m 점은 Y=1
above = (np.array([[0, 1.0, 3.0]]) - [0, cam_h, 0]) @ Rx.T
aw = (above @ R.T + t)[0]
assert abs(aw[1] - 1.0) < 0.03, aw
assert abs(aw[2] - 3.0) < 0.05 and abs(aw[0]) < 0.05, aw          # 앞쪽 3m = +Z 3

# 바닥/좌석 후보: 100x100 격자 (1cm 간격), 가운데 40x40 구역만 높이 0.45m 상자 윗면
from pipeline import surface_candidates
xs, zs = np.meshgrid(np.arange(100) * 0.01, 1 + np.arange(100)[::-1] * 0.01)
ys = np.zeros_like(xs)
ys[30:70, 30:70] = 0.45
cand, seats = surface_candidates(np.stack([xs, ys, zs], -1))
assert (cand[5:20, 5:95] == 1).all(), "바닥 후보 누락"         # 상자 경계 ±평균범위는 제외하고 확인
assert len(seats) == 1 and abs(seats[0]["height_m"] - 0.45) < 1e-6, seats
assert (cand[40:60, 40:60] == seats[0]["id"]).all(), "좌석 후보 누락"

# 같은 라벨 복수 인스턴스: 겹친 박스만 제거, 떨어진 두 소파는 둘 다 유지
from pipeline import nms, fit_box, obstacle_cloud, coordinate_contract
bx = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], float)
assert nms(bx, np.array([0.9, 0.8, 0.7])) == [0, 2]

# 3D 상자: 30° 돌아간 1.2x0.5m 상자의 윗면(높이 0.45)과 옆면 일부만 보임 → 바닥까지 추정
a = np.radians(30)
ax, pp = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
s1, s2 = rng.uniform(-0.6, 0.6, 4000), rng.uniform(-0.25, 0.25, 4000)
xz = np.array([1.0, 2.0]) + np.outer(s1, ax) + np.outer(s2, pp)
top = np.c_[xz[:, 0], np.full(4000, 0.45), xz[:, 1]]
side = top.copy(); side[:, 1] = rng.uniform(0.2, 0.45, 4000)
b = fit_box(np.r_[top, side])
assert abs(b["yaw_deg"] - 30) < 3, b["yaw_deg"]  # 최소 면적 탐색은 면적이 최소 근처에서 평평해 ±2° 정도 흔들림
assert abs(b["size_m"][0] - 1.2) < 0.15 and abs(b["size_m"][1] - 0.5) < 0.1, b["size_m"]
assert abs(b["size_m"][2] - 0.45) < 0.02 and b["evidence"]["bottom_to_floor"] == "inferred", b
assert np.allclose(np.mean(b["corners_world"], 0)[[0, 2]], [1.0, 2.0], atol=0.05)
assert b["yaw_reliable"]
r_, th = 0.4 * np.sqrt(rng.uniform(0, 1, 4000)), rng.uniform(0, 2 * np.pi, 4000)  # 원형 상판 → 회전각 의미 없음
assert not fit_box(np.c_[r_ * np.cos(th), np.full(4000, 0.8), r_ * np.sin(th)])["yaw_reliable"]
sq = rng.uniform(-0.4, 0.4, (4000, 2))  # 정사각형은 90° 단위로 각도가 정해짐
bs = fit_box(np.c_[sq[:, 0], np.full(4000, 0.8), sq[:, 1]])
assert bs["yaw_reliable"] and min(bs["yaw_deg"] % 90, 90 - bs["yaw_deg"] % 90) <= 4, bs["yaw_deg"]

# 장애물 점군: 바닥 높이 이하·floor 라벨 제외, 세 배열 길이 같고 픽셀이 원래 위치를 가리킴
pw = np.zeros((8, 8, 3)); pw[..., 1] = 0.5; pw[:4, :, 1] = 0.0
lab = np.full((8, 8), 3, np.uint8); lab[:, 6:] = 1
pts, ids, pix = obstacle_cloud(pw, lab, floor_ids={1}, stride=2)
assert len(pts) == len(ids) == len(pix) == 6, len(pts)
assert (ids == 3).all() and (pts[:, 1] == 0.5).all()
assert (pw[pix[:, 1], pix[:, 0], 1] == pts[:, 1]).all()

# 좌표계 손잡이: 지금 floor_frame은 왼손 좌표계
assert coordinate_contract({"cam_to_world": {"R": R.tolist()}}, 8, 8)["handedness"] == "left"
# 면(⑤): 카메라를 향한 수직 벽 x -1~1, y 0.1~1.5, z=2 → 법선은 카메라 쪽(-Z), 경계는 보이는 범위
from pipeline import fit_surface, build_surfaces
cam = np.array([0.0, 1.5, 0.0])
wall = np.c_[rng.uniform(-1, 1, 5000), rng.uniform(0.1, 1.5, 5000), 2 + rng.normal(0, 0.003, 5000)]
ws = fit_surface(wall, cam)
assert np.allclose(ws["normal_world"], [0, 0, -1], atol=0.02), ws["normal_world"]
assert abs(ws["size_m"][0] - 2.0) < 0.15 and abs(ws["size_m"][1] - 1.4) < 0.1, ws["size_m"]
bw = np.array(ws["boundary_world"])
assert bw.shape == (4, 3) and np.allclose(bw[:, 2], 2, atol=0.02) and abs(bw[:, 1].min() - 0.1) < 0.05, bw
assert ws["tilt_from_vertical_deg"] < 2

# 벤치: 위쪽 절반 = 등받이(z=2 수직, y 0.51~1.0), 아래쪽 절반 = 좌판(y 0.45, z 1.51~2.0)
r, c = np.mgrid[0:100, 0:100]
bench = np.stack([c * 0.01 - 0.5,
                  np.where(r < 50, 1.0 - r * 0.01, 0.45),
                  np.where(r < 50, 2.0, 2.0 - (r - 50) * 0.01)], -1)
lab = np.full((100, 100), 4, np.uint8)
cand_b = np.where(r >= 55, 2, 0).astype(np.uint8)
seats_b = [{"id": 2, "height_m": 0.45, "object_id": 4}]
surf = {s["id"]: s for s in build_surfaces(bench, lab, [{"id": 4, "label": "sofa"}], seats_b, cand_b, cam)}
assert set(surf) == {"backrest_4", "seat_2"}, list(surf)
assert surf["backrest_4"]["seat_ids"] == [2] and "lean" in surf["backrest_4"]["use"]
assert np.allclose(surf["backrest_4"]["normal_world"], [0, 0, -1], atol=0.05), surf["backrest_4"]
assert np.allclose(surf["seat_2"]["normal_world"], [0, 1, 0], atol=0.02), surf["seat_2"]["normal_world"]
assert min(np.array(surf["backrest_4"]["boundary_world"])[:, 1]) > 0.45  # 등받이는 좌판 위에서만
# 좌판뿐인 테이블은 등받이 없음
flat = bench.copy(); flat[..., 1] = 0.75; flat[..., 2] = 2.0 - r * 0.01
t_only = build_surfaces(flat, lab, [{"id": 4, "label": "table"}],
                        [{"id": 2, "height_m": 0.75, "object_id": 4}], np.full((100, 100), 2, np.uint8), cam)
assert [s["kind"] for s in t_only] == ["seat"], t_only

# 관측 판정(④): 카메라 = 월드(R=I, t=0), 모든 픽셀 깊이 2m
from pipeline import classify_points, observation_grid, infer_hidden_seats, VIS
K4 = {"fx": 100.0, "fy": 100.0, "cx": 50.0, "cy": 50.0}
dep = np.full((100, 100), 2.0)
st, pix = classify_points(np.array([[0, 0, 2.0], [0, 0, 3.0], [0, 0, 1.0], [0, 0, -1.0], [5, 0, 1.0]]),
                          dep, K4, np.eye(3), np.zeros(3))
assert st.tolist() == [VIS["observed"], VIS["occluded"], VIS["seen_past"], VIS["outside"], VIS["outside"]], st
assert pix[0].tolist() == [50, 50]

# 바닥 격자: 앞 테스트의 카메라(높이 1.5m, 30° 숙임)로 바닥 깊이를 만들고, 가운데 열들 앞에 가림막을 세움
Hh, Ww = 480, 640
uu, vv = np.meshgrid(np.arange(Ww) + 0.5, np.arange(Hh) + 0.5)
ray = np.stack([(uu - K["cx"]) / K["fx"], (vv - K["cy"]) / K["fy"], np.ones_like(uu)], -1)
nd = ray @ n
depth_f = np.where(nd < -1e-6, -d / np.minimum(nd, -1e-6), 50.0)  # 바닥 n·p + d = 0 과의 교점 z
depth_f[:, 300:340] = np.minimum(depth_f[:, 300:340], 1.0)      # 1m 앞 기둥이 바닥을 가림
obst = np.array([[1.01, 0.5, 3.01]])                               # 장애물 점 하나 (칸 경계 피함)
grid = observation_grid(depth_f, K, R, t, obst, (-2.0, 2.0), (1.5, 6.0))
cell = lambda x, z: grid[int((z - 1.5) // 0.05), int((x + 2.0) // 0.05)]
assert cell(-1.01, 3.01) == 1, "보이는 바닥 = 1"
assert cell(1.01, 3.01) == 2, "장애물 칸 = 2"
pc_hidden = (np.array([0.0, 0.0, 4.0]) - t) @ R
assert 300 <= pc_hidden[0] / pc_hidden[2] * K["fx"] + K["cx"] < 340  # 이 바닥점은 기둥 뒤
assert cell(0.0, 4.0) == 0, "가려진 바닥 = 0(미관측)"

# 가려진 좌석 추정: 같은 물체의 같은 높이 좌석 두 개 사이 구간
def seat(sid, x0, x1):
    return {"id": f"seat_{sid}", "kind": "seat", "object_id": 4, "seat_id": sid,
            "center_world": [(x0 + x1) / 2, 0.45, 2.0],
            "boundary_world": [[x0, 0.45, 1.8], [x1, 0.45, 1.8], [x1, 0.45, 2.2], [x0, 0.45, 2.2]]}
pair = [seat(3, -1.0, -0.6), seat(2, 0.6, 1.0)]
lab4 = np.full((Hh, Ww), 5, np.uint8)
hid = infer_hidden_seats(pair, np.full((Hh, Ww), 0.5), K, R, t, lab4)     # 전부 0.5m 앞에서 가려짐
assert len(hid) == 1 and hid[0]["evidence"] == "inferred" and hid[0]["usable_for_contact"] is False, hid
hb = np.array(hid[0]["boundary_world"])
assert abs(hb[:, 0].min() + 0.6) < 1e-6 and abs(hb[:, 0].max() - 0.6) < 0.06 and np.allclose(hb[:, 1], 0.45)
assert hid[0]["support"]["occluded_by_object_id"] == 5 and hid[0]["support"]["seat_ids"] == [3, 2]
assert infer_hidden_seats(pair, np.full((Hh, Ww), 50.0), K, R, t, lab4) == [], "너머가 보이면 = 비어 있음 → 추정 안 함"
pair[1]["center_world"][1] = 0.6
assert infer_hidden_seats(pair, np.full((Hh, Ww), 0.5), K, R, t, lab4) == [], "높이가 다르면 이어진 좌석 아님"
# 물체 마스크가 바닥으로 번진 경우: 바닥 높이 픽셀은 물체에서 빼고, 바닥뿐인 '물체'는 버림
from pipeline import build_3d
dep_b = depth_f.copy()
dep_b[:, 300:340] = np.minimum(dep_b[:, 300:340], 1.0)
full = np.ones((Hh, Ww), bool)
leak = np.zeros((Hh, Ww), bool); leak[400:, :200] = True            # 바닥만 덮은 '의자'
real = np.zeros((Hh, Ww), bool); real[:, 290:350] = True             # 기둥 + 양옆 바닥 조금
objs_b = [{"label": "floor", "score": 0.9, "box": [0, 0, Ww, Hh], "mask": full},
          {"label": "chair", "score": 0.5, "box": [0, 400, 200, Hh], "mask": leak},
          {"label": "chair", "score": 0.5, "box": [290, 0, 350, Hh], "mask": real}]
_, objects_b, lm_b = build_3d(dep_b, K, objs_b, Hh, Ww)
assert [o["label"] for o in objects_b] == ["floor", "chair"], [o["label"] for o in objects_b]
assert (lm_b[:, 300:340] == 2).all() and not (lm_b[:, 290:300] == 2).any(), "기둥만 남고 옆 바닥은 빠짐"
# 다른 라벨이 같은 물체를 잡음(테이블을 chair로도): 거의 같은 박스면 높은 점수만. 배경 라벨·떨어진 박스는 유지
from pipeline import dedupe_labels
found = [("table", [112, 377, 665, 905], 0.72), ("chair", [113, 378, 665, 906], 0.47),
         ("chair", [700, 300, 760, 500], 0.40), ("wall", [112, 377, 665, 905], 0.30)]
assert [f[0] for f in dedupe_labels(found)] == ["table", "chair", "wall"], dedupe_labels(found)
assert dedupe_labels(found)[1][1] == [700, 300, 760, 500]
# 겹친 픽셀 주인: 가까운 물체가 차지(넓이와 무관), 거의 다 가려진 중복 탐지는 제외, 배경은 맨 아래
from pipeline import assign_pixels
dep_a = np.full((100, 120), 3.0); dep_a[:, :60] = 0.9; dep_a[:, 110:] = 5.0
cols = lambda a, b: np.pad(np.ones((100, b - a), bool), ((0, 0), (a, 120 - b)))
A = {"label": "chair", "score": 0.5, "mask": cols(0, 60)}                     # 앞 의자 (좁음)
B = {"label": "chair", "score": 0.4, "mask": cols(40, 100)}                   # 뒤 의자 (40~60이 A와 겹침)
C = {"label": "chair", "score": 0.3, "mask": cols(45, 60) | cols(110, 111)}  # A의 일부를 다시 잡은 중복
W = {"label": "wall", "score": 0.9, "mask": cols(0, 120)}
kept, lm_a = assign_pixels([B, C, W, A], dep_a)
assert [o["score"] for o in kept] == [0.9, 0.4, 0.5], [o["score"] for o in kept]  # 벽, 뒤 의자, 앞 의자 순 / C 제외
assert (lm_a[:, 40:60] == 3).all() and (lm_a[:, 60:100] == 2).all() and (lm_a[:, 100:] == 1).all()
# 깊이 신뢰 영역(depth_validity): 값 없음 / 경계에서 튀는 깊이 / 바닥 아래(반사) → 무효, 매끈한 면은 유효
from pipeline import depth_validity
dv = np.full((100, 100), 2.0)
dv[:, 50:] = 3.0                     # 2m → 3m 계단: 경계 픽셀은 떠 있는 점
dv[10, 10], dv[20, 20] = np.nan, 0.0
dv[60:, :40] = 2.0 + np.arange(40) * 0.002  # 완만한 기울기(픽셀당 0.1%)는 정상 면
pw_v = np.zeros((100, 100, 3)); pw_v[..., 1] = 0.5; pw_v[80:90, 70:80, 1] = -0.3  # 바닥 아래 30cm
ok_v, why = depth_validity(dv, pw_v)
assert ok_v.dtype == bool and ok_v.shape == (100, 100)
assert not ok_v[10, 10] and not ok_v[20, 20], "값 없음·0은 무효"
assert not ok_v[30, 49] and not ok_v[30, 50], "깊이 계단 경계는 무효"
assert ok_v[30, 20] and ok_v[30, 80] and ok_v[70, 5:35].all(), "매끈한 면은 유효"
assert not ok_v[85, 75] and ok_v[85, 65], "바닥 아래 점은 무효"
assert why["nonfinite"] == 2 and why["below_floor"] == 100 and why["edge"] > 0, why
ok_nofloor, why2 = depth_validity(dv)                # 바닥을 못 찾으면 바닥 아래 판정은 생략
assert ok_nofloor[85, 75] and "below_floor" not in why2
# 좌석-물체 연결: 벽 위는 제외, 탐지된 물체 위는 연결, 라벨 없는 곳은 모양만으로 인정
from pipeline import link_seats
lm_s = np.zeros((40, 30), np.uint8); lm_s[:, 10:20] = 1; lm_s[:, 20:] = 2      # 0 미분류 | 1 wall | 2 chair
cand_s = np.zeros((40, 30), np.uint8); cand_s[5:15, 2:8] = 2; cand_s[5:15, 12:18] = 3; cand_s[5:15, 22:28] = 4
cand_s[25:35, 2:8] = 5                                                          # 라벨 없는 곳, 위에 선반 있음
rr, cc = np.mgrid[0:40, 0:30]
pw_s = np.stack([cc * 0.1, np.zeros((40, 30)), rr * 0.1], -1)                  # 픽셀마다 다른 X·Z
for sid, hgt in ((2, 0.45), (3, 0.4), (4, 0.46), (5, 0.45)):
    pw_s[cand_s == sid, 1] = hgt
pw_s[20:24, 2:8, 1], pw_s[20:24, 2:8, 2] = 0.9, 3.0                            # 좌석 5 바로 위 0.45m 높이의 선반 판
seats_s = [{"id": 2, "height_m": 0.45}, {"id": 3, "height_m": 0.4}, {"id": 4, "height_m": 0.46}, {"id": 5, "height_m": 0.45}]
objs_s = [{"id": 1, "label": "wall"}, {"id": 2, "label": "chair"}]
linked, cand_l, rejected = link_seats(seats_s, cand_s, lm_s, objs_s, pw_s, min_geom_px=50)
by = {s["id"]: s for s in linked}
assert set(by) == {2, 4}, "벽 위 좌석(3)·위가 막힌 좌석(5) 제외"
assert by[2]["object_id"] is None and by[2]["on_object"] is None and by[2]["evidence"] == "geometry_only"
assert by[4]["object_id"] == 2 and by[4]["on_object"] == "chair" and by[4]["evidence"] == "detected_object"
assert {r["id"]: r["reason"] for r in rejected} == {3: "on_background", 5: "blocked_above"}, rejected
assert not (cand_l == 3).any() and not (cand_l == 5).any() and (cand_s == 3).any(), "후보 지도에서도 제외, 입력은 그대로"
_, _, rej_small = link_seats(seats_s, cand_s, lm_s, objs_s, pw_s, min_geom_px=100)  # 라벨 없는 좌석은 최소 크기 필요
assert {r["id"]: r["reason"] for r in rej_small}[2] == "too_small_without_label"
# 물체가 없는(object_id None) 좌석끼리는 같은 물체로 보지 않음 → 가려진 좌석 추정 안 함
pair_none = [seat(3, -1.0, -0.6), seat(2, 0.6, 1.0)]
for s in pair_none:
    s["object_id"] = None
assert infer_hidden_seats(pair_none, np.full((Hh, Ww), 0.5), K, R, t, lab4) == []

# 카메라·배율 근거: EXIF 초점 / 가정 초점(--focal35) / 둘 다 없으면 중단, 보정 근거와 카메라 높이 상식 검사
from pipeline import intrinsics_from_exif, camera_source, scale_evidence


class FakeExif(dict):  # PIL Exif 흉내: get(태그), get_ifd(0x8769) → EXIF 하위 태그
    def __init__(self, base, sub):
        super().__init__(base)
        self.sub = sub

    def get_ifd(self, _):
        return self.sub


ex_ok, ex_none = FakeExif({0x0112: 6}, {0xA405: 24}), FakeExif({}, {})
assert abs(intrinsics_from_exif(ex_ok, 4284, 5712)["fx"] - 24 / 36 * 5712) < 1e-9
assert intrinsics_from_exif(ex_none, 400, 300, fallback_f35=36)["fx"] == 400
try:
    intrinsics_from_exif(ex_none, 400, 300)
    raise AssertionError("초점 정보 없으면 중단해야 함")
except SystemExit:
    pass
cs = camera_source(ex_ok, {"focal_35mm": 24.0}, (4284, 5712), 0.5)
assert cs["intrinsics"] == "exif_35mm" and not cs["assumed"] and cs["rotation_cw_deg"] == 90 and cs["resized_to"] == [2142, 2856]
cs2 = camera_source(ex_none, {"focal_35mm": 35.0}, (447, 447), 1.0)
assert cs2["intrinsics"] == "assumed_35mm" and cs2["assumed"] and cs2["exif_orientation"] == 1 and not cs2["mirrored"]
se = scale_evidence({"ref": "table = 0.80", "before_m": 0.84, "depth_scale": 0.952}, {"camera_height_m": 2.4})
assert se["calibrated"] and se["reference"]["label"] == "table" and abs(se["reference"]["relative_error"] - 0.05) < 1e-9
assert se["sanity"]["ok"] is False, "카메라 높이 2.4m는 손에 든 폰 범위 밖"
se0 = scale_evidence(None, None)
assert not se0["calibrated"] and se0["reference"] is None and se0["sanity"] is None and se0["method"] == "metric_model"
print("geometry OK", round(d, 4), round(ratio, 3))
