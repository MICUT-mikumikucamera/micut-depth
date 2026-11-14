"""산출 폴더 → 사람이 보는 그림 (out/시각화/<사진이름>/). 실행: python visualize.py out/sample1 [out/manychairs ...]
masks·candidates·depth_mm·observation_grid PNG는 값이 작아 뷰어에서 검게 보이는 게 정상 → 색을 입힌 그림을 따로 저장."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIS_DIR = Path("out") / "시각화"
PAL = np.array([(230, 60, 60), (60, 140, 240), (250, 170, 30), (60, 190, 90), (190, 80, 230), (0, 200, 200),
                (240, 110, 180), (160, 110, 60), (140, 210, 40), (255, 220, 0), (40, 90, 170), (210, 210, 120)], np.uint8)
GRAY, GREEN, ORANGE, RED, MAGENTA = (150, 150, 150), (40, 200, 80), (255, 140, 0), (230, 60, 60), (255, 0, 255)


def font(size=16):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", size)  # 한글 범례
    except OSError:
        return ImageFont.load_default()


def color(i):
    return GRAY if i == 0 else tuple(int(v) for v in PAL[(i - 1) % len(PAL)])


def with_legend(img, title, items):
    """그림 아래에 제목 + (색, 글) 범례 줄을 붙임. 폭을 넘으면 줄바꿈."""
    f, rows, row, x = font(15), [], [], 10
    for c, t in items:
        wdt = 22 + int(f.getlength(t)) + 14
        if row and x + wdt > img.width:
            rows.append(row); row, x = [], 10
        row.append((x, c, t)); x += wdt
    rows.append(row)
    out = Image.new("RGB", (img.width, img.height + 30 + 24 * len(rows)), (18, 18, 22))
    out.paste(img, (0, 0)); dr = ImageDraw.Draw(out)
    dr.text((10, img.height + 5), title, fill=(255, 255, 255), font=font(17))
    for r, row in enumerate(rows):
        y = img.height + 32 + 24 * r
        for x, c, t in row:
            dr.rectangle([x, y + 3, x + 14, y + 17], fill=c)
            dr.text((x + 20, y), t, fill=(230, 230, 230), font=f)
    return out


def tint(photo, mask, rgb, a=0.6):
    out = photo.astype(float)
    out[mask] = out[mask] * (1 - a) + np.array(rgb) * a
    return out


def label_at(dr, mask, text):
    v, u = np.nonzero(mask)
    if len(u):
        dr.text((float(np.median(u)) - 10, float(np.median(v)) - 8), text, fill=(255, 255, 255), font=font(15),
                stroke_width=2, stroke_fill=(0, 0, 0))


def masks_view(o, info, photo):
    m = np.array(Image.open(o / "masks.png"))
    out = photo.astype(float) * 0.45
    for obj in info["objects"]:
        out = tint(out, m == obj["id"], color(obj["id"]), 0.7)
    img = Image.fromarray(out.astype(np.uint8)); dr = ImageDraw.Draw(img)
    for obj in info["objects"]:
        label_at(dr, m == obj["id"], f"{obj['id']} {obj['label']}")
    return with_legend(img, "masks.png  픽셀값 = objects[].id (어두운 원본 = 0 미분류)",
                       [(color(o_["id"]), f"{o_['id']} {o_['label']} ({o_['score']:.2f})") for o_ in info["objects"]])


def candidates_view(o, info, photo):
    c = np.array(Image.open(o / "candidates.png"))
    out = tint(tint(photo.astype(float) * 0.4, c == 1, GREEN, 0.7), c >= 2, ORANGE, 0.75)
    img = Image.fromarray(out.astype(np.uint8)); dr = ImageDraw.Draw(img)
    for s in info["candidates"]["seats"]:
        label_at(dr, c == s["id"], f"좌석 {s['id']} {s['height_m']}m")
    return with_legend(img, "candidates.png  1 = 바닥 후보, 2 이상 = 좌석 후보 id",
                       [(GREEN, "바닥 후보"), (ORANGE, "좌석 후보 (on_object로 테이블 거르기)")])


def depth_view(o, info, photo):
    d = np.load(o / "depth.npy")
    lo, hi = float(d.min()), float(d.max())
    stops = np.array([(255, 240, 80), (240, 90, 40), (150, 40, 140), (40, 40, 120)], float)  # 가까움 → 멂
    ramp = lambda t: np.stack([np.interp(t, np.linspace(0, 1, 4), stops[:, k]) for k in range(3)], -1)
    img = Image.fromarray(ramp((d - lo) / (hi - lo + 1e-9)).astype(np.uint8))
    bar = Image.new("RGB", (img.width, 40), (18, 18, 22)); dr = ImageDraw.Draw(bar)
    for x in range(10, img.width - 10):
        dr.line([(x, 4), (x, 18)], fill=tuple(int(v) for v in ramp((x - 10) / (img.width - 20))))
    for k in range(5):
        dr.text((10 + k / 4 * (img.width - 60), 20), f"{lo + k / 4 * (hi - lo):.2f}m", fill=(230, 230, 230), font=font(13))
    full = Image.new("RGB", (img.width, img.height + 40)); full.paste(img, (0, 0)); full.paste(bar, (0, img.height))
    return with_legend(full, "depth.npy / depth_mm.png  카메라 정면 거리 (노랑 가까움 → 남색 멂)", [])


def validity_view(o, info, photo):
    v = np.array(Image.open(o / "depth_validity.png")) == 0
    img = Image.fromarray(tint(photo.astype(float) * 0.6, v, MAGENTA, 0.85).astype(np.uint8))
    dv = info["depth_validity"]
    return with_legend(img, f"depth_validity.png  유효 {dv['valid_ratio']:.1%}",
                       [(MAGENTA, "무효(0): " + ", ".join(f"{k} {n}px" for k, n in dv["invalid_reasons_px"].items()))])


def grid_view(o, info, photo):
    g = np.array(Image.open(o / "observation_grid.png"))
    ob, k = info["observation"], 12
    rgb = np.array([(70, 70, 75), GREEN, RED], np.uint8)[g][::-1]  # 위 = 먼 쪽
    img = Image.fromarray(rgb).resize((g.shape[1] * k, g.shape[0] * k), Image.NEAREST); dr = ImageDraw.Draw(img)
    x0, z0, cell = ob["x_range_m"][0], ob["z_range_m"][0], ob["cell_m"]
    cu, cv = (0 - x0) / cell * k, img.height - (0 - z0) / cell * k
    dr.polygon([(cu, cv - 14), (cu - 8, cv + 2), (cu + 8, cv + 2)], outline=(255, 255, 255), width=2)
    dr.text((cu + 10, cv - 16), "카메라", fill=(255, 255, 255), font=font(14))
    dr.line([(10, img.height - 12), (10 + k / cell, img.height - 12)], fill=(255, 255, 255), width=3)
    dr.text((14, img.height - 32), "1 m", fill=(255, 255, 255), font=font(14))
    n = ob["counts"]
    return with_legend(img, "observation_grid.png  바닥을 위에서 본 5cm 격자 (위 = 먼 쪽)",
                       [((70, 70, 75), f"0 미관측 {n['unobserved']}"), (GREEN, f"1 비어 있음 {n['free']}"),
                        (RED, f"2 막힘 {n['occupied']}")])


def project(info, p):
    K, T = info["camera"], info["ground_plane"]["cam_to_world"]
    c = (np.asarray(p, float) - np.array(T["t"])) @ np.array(T["R"])
    return K["fx"] * c[..., 0] / c[..., 2] + K["cx"], K["fy"] * c[..., 1] / c[..., 2] + K["cy"]


def surfaces_view(o, info, photo):
    img = Image.fromarray((photo * 0.6).astype(np.uint8)); dr = ImageDraw.Draw(img)
    cols = {"wall": (80, 140, 255), "backrest": RED, "seat": ORANGE}
    for s, dash in [(s, False) for s in info["surfaces"]] + [(s, True) for s in info["inferred_surfaces"]]:
        u, v = project(info, s["boundary_world"])
        pts = list(zip(u, v)) + [(u[0], v[0])]
        c = (255, 255, 255) if dash else cols[s["kind"]]
        for a, b in zip(pts, pts[1:]):
            if dash:  # 추정 면은 점선
                for t in np.arange(0, 1, 0.1):
                    dr.line([tuple(np.add(a, np.subtract(b, a) * t)), tuple(np.add(a, np.subtract(b, a) * (t + 0.05)))],
                            fill=c, width=3)
            else:
                dr.line([a, b], fill=c, width=4)
        cu, cv = project(info, s["center_world"])
        dr.text((float(cu) - 30, float(cv) - 8), s["id"], fill=(255, 255, 255), font=font(14),
                stroke_width=2, stroke_fill=(0, 0, 0))
    return with_legend(img, "surfaces / inferred_surfaces  면 경계를 사진에 투영",
                       [(cols["wall"], "벽"), (RED, "등받이"), (ORANGE, "좌석"), ((255, 255, 255), "점선 = 추정 면(접촉 불가)")])


def obstacles_view(o, info, photo):
    z = np.load(o / "obstacles.npz")
    P, ids, pix = z["points_world"], z["object_ids"], z["source_pixels"]
    col = np.array([color(int(i)) for i in ids], np.uint8)
    S = 520

    def panel(a, b, title):
        lo, hi = np.percentile(P[:, [a, b]], [0.5, 99.5], 0)
        span, c = (hi - lo).max() * 1.08, (lo + hi) / 2
        u = ((P[:, a] - c[0]) / span + 0.5) * S
        v = S - ((P[:, b] - c[1]) / span + 0.5) * S
        arr = np.full((S, S, 3), 22, np.uint8)
        ok = (u >= 0) & (u < S) & (v >= 0) & (v < S)
        order = np.argsort(-P[:, 2])  # 먼 점부터 → 가까운 점이 위
        order = order[ok[order]]
        arr[v[order].astype(int), u[order].astype(int)] = col[order]
        im = Image.fromarray(arr); dr = ImageDraw.Draw(im)
        dr.line([(15, S - 15), (15 + S / span, S - 15)], fill=(255, 255, 255), width=3)
        dr.text((18, S - 36), "1 m", fill=(255, 255, 255), font=font(13))
        dr.text((10, 6), title, fill=(255, 255, 255), font=font(14))
        return im

    arr = (photo * 0.35).astype(np.uint8)
    for (uu, vv), c in zip(pix, col):
        arr[max(vv - 1, 0):vv + 2, max(uu - 1, 0):uu + 2] = c
    ph = Image.fromarray(arr); ph = ph.resize((int(S * ph.width / ph.height), S))
    panels = [ph, panel(0, 2, "위에서 (X 오른쪽, 위 = 먼 쪽)"), panel(0, 1, "정면 (X, Y 위)"),
              panel(2, 1, "옆에서 (오른쪽 = 먼 쪽, Y 위)")]
    img = Image.new("RGB", (sum(p.width for p in panels) + 30, S), (10, 10, 12)); x = 0
    for p in panels:
        img.paste(p, (x, 0)); x += p.width + 10
    names = {ob["id"]: ob["label"] for ob in info["objects"]}
    cnt = {int(i): int((ids == i).sum()) for i in np.unique(ids)}
    return with_legend(img, f"obstacles.npz  관측 표면 점 {len(P)}개 (내부 부피 아님)",
                       [(color(i), f"{i} {names.get(i, '이름 없음')} {n}") for i, n in sorted(cnt.items())])


VIEWS = {"1_masks": masks_view, "2_candidates": candidates_view, "3_depth": depth_view,
         "4_depth_validity": validity_view, "5_surfaces": surfaces_view, "6_observation_grid": grid_view,
         "7_obstacles": obstacles_view}
NEEDS_FLOOR = {"5_surfaces", "6_observation_grid", "7_obstacles"}  # 바닥 없으면 해당 데이터가 없음


def main():
    for arg in sys.argv[1:] or ["out/sample1"]:
        o = Path(arg)
        info = json.loads((o / "spatial_info.json").read_text(encoding="utf-8"))
        photo = np.asarray(Image.open(o / "image.jpg").convert("RGB")).astype(float)
        dest = VIS_DIR / o.name
        dest.mkdir(parents=True, exist_ok=True)
        for name, fn in VIEWS.items():
            if name in NEEDS_FLOOR and info["ground_plane"] is None:
                continue
            fn(o, info, photo).save(dest / f"{name}.jpg", quality=92)
        print(f"{o.name}: {dest}")


if __name__ == "__main__":
    main()
