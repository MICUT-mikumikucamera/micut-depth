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
print("geometry OK", round(d, 4), round(ratio, 3))
