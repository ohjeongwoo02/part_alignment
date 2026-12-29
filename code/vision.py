"""깊이 사진에서 부품을 찾고 방향(0~360°)을 잰다. 학습한 모델을 쓰지 않는다.

작업대에서 얼마나 솟았는지(높이)로 부품을 찾고, 설정 파일의 치수(지름, 몸통 높이)와 맞으면 그 부품으로 본다.
- block  : 몸통 위로 솟은 단자대가 가운데에서 어느 쪽에 있나 (고정자, 360°)
- box    : 네모난 물건. 치수를 미리 적지 않고 사진에서 잰다. 긴 변이 어느 쪽으로 뻗었나 (칠판지우개, 180°마다 같은 모양)
- groove : 윗면보다 낮은 홈이 어느 쪽으로 길게 뻗었나 (올덤 디스크, 180°마다 같은 모양)
각도와 좌표는 모두 로봇 베이스 기준이다. +X가 0°, 위에서 봐서 반시계가 +다.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

H_MIN_MM = 8.0      # 작업대에서 이만큼 솟으면 물건으로 본다 (고정자의 5 mm 볼트 귀는 뺀다)
AREA_MIN_PX = 1500  # 이보다 작은 덩어리는 잡음으로 본다
BAND_MM = 3.0       # 높이가 이만큼 안이면 같은 면으로 본다
RADIUS_TOL_MM = 2.0


def turn_deg(now: float, target: float, symmetry: float = 360.0) -> float:
    """now에서 target까지 짧은 쪽으로 도는 각도. +는 반시계, -는 시계."""
    d = (target - now) % symmetry
    return d - symmetry if d > symmetry / 2 else d


class Camera:
    """D6 보정 파일로 깊이 사진을 로봇 좌표(mm)로 바꾼다. 빈 작업대 사진으로 작업대 면을 구한다."""

    def __init__(self, code: Path, floor: np.ndarray | None = None) -> None:
        self.k = json.loads((code / "D6" / "intrinsics.json").read_text(encoding="utf-8"))
        self.t = np.array(json.loads((code / "D6" / "T_base_cam.json").read_text(encoding="utf-8"))["T_base_cam"], float)
        if floor is None:
            floor = read_depth(code / "D5" / "captures" / "floor_depth.tiff")
        x, y, z = self.to_base(floor)
        ok = np.isfinite(z)
        a, b = np.c_[x[ok], y[ok], np.ones(ok.sum())], z[ok]
        use = np.ones(len(b), bool)
        for _ in range(4):  # 튀는 점을 빼 가며 평면을 맞춘다
            self.plane = np.linalg.lstsq(a[use], b[use], rcond=None)[0]
            use = np.abs(b - a @ self.plane) < 2.0
        if use.mean() < 0.8:
            raise SystemExit("빈 작업대 사진이 평평하지 않습니다. 작업대를 비우고 code/D5에서 python 1_capture_scene.py new로 다시 찍으세요.")

    def to_base(self, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k, t = self.k, self.t
        z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(float)
        v, u = np.indices(z.shape)
        cx, cy = (u - k["cx"]) * z / k["fx"], (v - k["cy"]) * z / k["fy"]
        return tuple(t[i, 0] * cx + t[i, 1] * cy + t[i, 2] * z + t[i, 3] for i in range(3))

    def to_pixel(self, x: float, y: float, z: float) -> tuple[int, int]:
        c = self.t[:3, :3].T @ (np.array([x, y, z]) - self.t[:3, 3])
        return round(self.k["fx"] * c[0] / c[2] + self.k["cx"]), round(self.k["fy"] * c[1] / c[2] + self.k["cy"])

    def table_z(self, x: float, y: float) -> float:
        return float(self.plane @ (x, y, 1.0))


def read_depth(path: Path) -> np.ndarray:
    # cv2.imread는 한글이 든 폴더를 못 열 수 있어 바이트로 읽는다
    depth = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED) if path.exists() else None
    if depth is None:
        raise SystemExit(f"{path}를 읽지 못했습니다.")
    return depth


def find(depth: np.ndarray, cam: Camera, part: dict, base_mm=lambda x, y: 0.0) -> list[dict]:
    """사진 속 물건마다 {x, y, deg, known, why, top_mm}. base_mm(x, y)는 그 자리 받침 두께다."""
    x, y, z = cam.to_base(depth)
    h = z - (cam.plane[0] * x + cam.plane[1] * y + cam.plane[2])
    up = (np.nan_to_num(h, nan=0.0) > H_MIN_MM).astype(np.uint8)
    up = cv2.morphologyEx(up, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(up)
    items = []
    for i in range(1, n):
        left, top, w, tall, area = stats[i]
        if area < AREA_MIN_PX:
            continue
        cut = np.s_[top:top + tall, left:left + w]
        on = (labels[cut] == i) & np.isfinite(h[cut])
        px, py, ph = x[cut][on], y[cut][on], h[cut][on]
        edge = left == 0 or top == 0 or left + w == depth.shape[1] or top + tall == depth.shape[0]
        items.append(measure(px, py, ph - base_mm(float(np.median(px)), float(np.median(py))), part, edge))
    return sorted(items, key=lambda o: (round(o["x"] / 40), o["y"]))


def measure(x: np.ndarray, y: np.ndarray, h: np.ndarray, part: dict, edge: bool) -> dict:
    item = {"x": float((x.min() + x.max()) / 2), "y": float((y.min() + y.max()) / 2), "deg": None, "known": False,
            "why": "", "top_mm": round(float(np.percentile(h, 98)), 1)}
    item["half_mm"] = round(float(np.hypot(x - item["x"], y - item["y"]).max()), 1)  # 가운데에서 가장 먼 곳까지

    def unknown(why: str) -> dict:
        return {**item, "why": why}

    if edge:
        return unknown("사진 끝에 걸림")
    if part["feature"] == "box":
        return measure_box(x, y, h, item)
    if abs(item["top_mm"] - part["top_h_mm"]) > BAND_MM:
        return unknown(f"높이 {item['top_mm']} mm (맞는 부품은 {part['top_h_mm']:.0f})")
    body = np.abs(h - part["body_h_mm"]) < BAND_MM
    if body.sum() < AREA_MIN_PX:
        return unknown("몸통 윗면이 안 보임")
    if part["feature"] == "block":
        mark = h > item["top_mm"] - 2.0  # 단자대 윗면만 쓴다. 옆면까지 넣으면 카메라 쪽으로 쏠린다
        side = (float(np.median(x[mark])), float(np.median(y[mark])))
    else:
        mark, side = np.abs(h - part["groove_h_mm"]) < BAND_MM, None
    circle = fit_circle(x[body], y[body], part["radius_mm"], side)
    if circle is None:
        return unknown("둥근 몸통이 아님")
    cx, cy, r = circle
    item.update(x=cx, y=cy)
    if abs(r - part["radius_mm"]) > RADIUS_TOL_MM:
        return unknown(f"반지름 {r:.1f} mm (맞는 부품은 {part['radius_mm']:.0f})")

    dx, dy = x - cx, y - cy
    if part["feature"] == "block":
        if not 0.02 < mark.mean() < 0.25:
            return unknown("단자대가 안 보임")
        mx, my = float(dx[mark].mean()), float(dy[mark].mean())
        if not 10 < math.hypot(mx, my) < r:
            return unknown("단자대 자리가 다름")
        deg = math.degrees(math.atan2(my, mx))
    else:
        mark &= np.hypot(dx, dy) < r - 1.5  # 옆면을 뺀다
        if mark.mean() < 0.08:
            return unknown("홈이 안 보임")
        value, vector = np.linalg.eigh(np.cov(np.vstack([dx[mark], dy[mark]])))
        if value[1] < 4 * value[0]:
            return unknown("홈이 길쭉하지 않음")
        deg = math.degrees(math.atan2(vector[1, 1], vector[0, 1]))
    item.update(known=True, deg=round(turn_deg(0.0, deg, part["symmetry_deg"]), 2))
    return item


def fit_circle(x: np.ndarray, y: np.ndarray, r0: float, side: tuple[float, float] | None) -> tuple[float, float, float] | None:
    """몸통 바깥 둘레에 원을 맞춰 (가운데 x, y, 반지름). side(단자대) 쪽 둘레는 가려지므로 뺀다."""
    c = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2])
    r = r0
    for _ in range(8):
        dx, dy = x - c[0], y - c[1]
        dist, bins = np.hypot(dx, dy), np.floor((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * 72).astype(int) % 72
        rim = []
        for b in range(72):
            on = bins == b
            if on.sum() < 5:
                continue
            a = (b + 0.5) * 5 - 180
            if side and abs(turn_deg(a, math.degrees(math.atan2(side[1] - c[1], side[0] - c[0])))) < 45:
                continue
            rim.append((math.radians(a), float(np.percentile(dist[on], 97))))
        if len(rim) < 24:
            return None
        ang, d = np.array(rim).T
        keep = np.abs(d - np.median(d)) < 2.5
        if keep.sum() < 24:
            return None
        step = np.linalg.lstsq(np.c_[np.cos(ang[keep]), np.sin(ang[keep]), np.ones(keep.sum())], d[keep], rcond=None)[0]
        c, r = c + step[:2], float(step[2])
        if np.hypot(*step[:2]) < 0.01:
            break
    return float(c[0]), float(c[1]), r


def measure_box(x: np.ndarray, y: np.ndarray, h: np.ndarray, item: dict) -> dict:
    """윗면을 감싸는 가장 작은 네모로 가운데, 긴 변 방향, 길이와 폭을 잰다."""
    top = h > item["top_mm"] * 0.75  # 비스듬히 보인 옆면을 뺀다
    points = np.c_[x[top], y[top]].astype(np.float32)
    (cx, cy), (a, b), deg = cv2.minAreaRect(points)
    if a < b:
        a, b, deg = b, a, deg + 90
    if cv2.contourArea(cv2.convexHull(points)) < 0.88 * a * b:
        return {**item, "why": "네모난 모양이 아님"}
    if a < 1.2 * b:
        return {**item, "why": f"{a:.0f} x {b:.0f} mm라 긴 변을 알 수 없음"}
    return {**item, "x": float(cx), "y": float(cy), "known": True, "deg": round(turn_deg(0.0, deg, 180.0), 2),
            "long_mm": round(a, 1), "wide_mm": round(b, 1)}


def draw(color: np.ndarray, cam: Camera, items: list[dict], target_deg: float) -> np.ndarray:
    """찾은 부품마다 실제 방향(빨강)과 목표 방향(흰색)을 그린다. 모르는 물건은 보라색 동그라미."""
    out = color.copy()
    for o in items:
        z = cam.table_z(o["x"], o["y"]) + o["top_mm"]
        p = cam.to_pixel(o["x"], o["y"], z)
        if not o["known"]:
            cv2.circle(out, p, 85, (181, 63, 109), 6)
            continue
        for deg, bgr, wide in ((target_deg, (255, 255, 255), 8), (o["deg"], (27, 39, 211), 4)):
            a = math.radians(deg)
            cv2.line(out, p, cam.to_pixel(o["x"] + 34 * math.cos(a), o["y"] + 34 * math.sin(a), z), bgr, wide, cv2.LINE_AA)
        cv2.putText(out, f"{o['deg']:.1f}", (p[0] - 45, p[1] + 105), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.putText(out, f"{o['deg']:.1f}", (p[0] - 45, p[1] + 105), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2, cv2.LINE_AA)
    return out
