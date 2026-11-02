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
print("geometry OK", round(d, 4), round(ratio, 3))
