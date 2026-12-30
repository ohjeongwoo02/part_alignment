"""깊이 사진에서 부품 하나를 찾아 가운데와 각도를 잰다. 학습한 모델을 쓰지 않는다. 로봇을 움직이지 않는다.

각도와 좌표는 로봇 베이스 기준이다. +X가 0°, 위에서 봐서 반시계가 +다. 부품 크기는 적어 두지 않고 사진에서 잰다.
  hub    올덤 커플링 허브: 윗면보다 낮은 홈이 길게 뻗은 방향 (180° 돌려도 같다)
  stator TMED 스테이터   : 몸통 위로 솟은 단자대가 있는 쪽
  motor  스텝모터        : 네모난 몸통에서 커넥터가 튀어나온 쪽
  eraser 칠판지우개(시험): 긴 변 방향 (180° 돌려도 같다)
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

import vision
from vision import turn_deg

PARTS = {  # 이름, 몇 도마다 같은 모양인가
    "hub": ("올덤 커플링 허브", 180.0),
    "stator": ("TMED 스테이터", 360.0),
    "motor": ("스텝모터", 360.0),
    "eraser": ("칠판지우개", 180.0),
}
RISE_MM = 8.0        # 빈 작업대보다 이만큼 솟으면 물건으로 본다
GRIPPER_MM = 150         # 작업대에서 이보다 높으면 부품이 아니라 손목에 달린 그리퍼다. 실제 사진에서 310~320 mm로 찍힌다
AREA_MIN_PX = 1500   # 이보다 작은 덩어리는 잡음으로 본다
CHIP_PX = 12         # 큰 물건에서 이 안에 붙은 작은 조각은 옆면의 잡음으로 본다
EDGE_PX = 3          # 깊이가 안 나오는 곳(사진 끝, 그리퍼 자리)에서 이보다 가까우면 잘린 것으로 본다
FLOOR_TOL_MM = 4.0   # 지금 사진의 빈 곳이 빈 작업대 사진과 이보다 다르면 멈춘다


class CannotMeasure(Exception):
    """각도를 믿을 수 없다. 로봇을 움직이면 안 된다."""


class Eye(vision.Camera):
    """깊이 사진 → 로봇 좌표. 빈 작업대 사진과 비교해 물건을 찾는다. 벨트가 놓인 채로 빈 사진을 찍으면 벨트 높이도 저절로 반영된다."""

    def __init__(self, code: Path, fix: dict | None = None) -> None:
        """fix는 grip_fix.json의 어긋남. 로봇 좌표를 turn_deg만큼 돌리고 (x, y)를 더한 것이 사진 좌표다. 거꾸로 되돌린다."""
        self.k = json.loads((code / "D6" / "intrinsics.json").read_text(encoding="utf-8"))
        self.t = np.array(json.loads((code / "D6" / "T_base_cam.json").read_text(encoding="utf-8"))["T_base_cam"], float)
        if fix:
            c, s = math.cos(math.radians(fix["turn_deg"])), math.sin(math.radians(fix["turn_deg"]))
            back = np.eye(4)
            back[:2, :2] = [[c, s], [-s, c]]
            back[:2, 3] = -back[:2, :2] @ [fix["x"], fix["y"]]
            self.t = back @ self.t
        self.floor = vision.read_depth(code / "D5" / "captures" / "floor_depth.tiff").astype(float)
        self.floor[~(self.floor > 0)] = np.nan
        self.fx, self.fy, self.fz = self.to_base(self.floor)
        none = cv2.copyMakeBorder((~np.isfinite(self.floor)).astype(np.uint8), 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=1)
        none = cv2.morphologyEx(none, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8))  # 작은 구멍은 잡음이라 뺀다
        self.blind = cv2.dilate(none, np.ones((2 * EDGE_PX + 1,) * 2, np.uint8))[30:-30, 30:-30] > 0

    def table_z(self, x: float, y: float) -> float:
        """빈 작업대 사진에서 (x, y) 둘레 15 mm의 높이. 벨트 위면 벨트 윗면 높이다."""
        near = np.hypot(self.fx - x, self.fy - y) < 15
        if near.sum() < 100:
            raise CannotMeasure(f"X {x:.0f} Y {y:.0f}은 빈 작업대 사진에 안 보이는 자리입니다. 카메라에 보이는 자리로 옮기세요.")
        return float(np.median(self.fz[near]))

    def find(self, depth: np.ndarray) -> list[dict]:
        """물건마다 점들(x, y, h)과 가운데. h는 바닥에서 잰 높이(mm)."""
        depth = np.where(depth > 0, depth, np.nan).astype(float)
        rise = self.floor - depth
        # 물건은 솟기만 한다. 사진 대부분을 차지하는 빈 곳의 차이가 0이 아니면 로봇이나 카메라, 작업대가 움직인 것이다
        off = float(np.nanmedian(rise[np.abs(rise) < 80]))
        if abs(off) > FLOOR_TOL_MM:
            raise CannotMeasure(f"빈 작업대 사진과 지금 작업대 높이가 {abs(off):.0f} mm 다릅니다. 촬영 자세에서 작업대를 비우고 code/D5의 python 1_capture_scene.py new로 다시 찍으세요.")
        up = cv2.morphologyEx((np.nan_to_num(rise) > RISE_MM).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(up)
        # 검고 번들거리는 옆면은 깊이가 튀어 몸통에서 떨어진 조각으로 보인다. 큰 물건 바로 옆의 작은 조각은 다른 물건으로 세지 않는다
        for i in range(1, n):
            if stats[i][4] >= AREA_MIN_PX:
                around = cv2.dilate((labels == i).astype(np.uint8), np.ones((2 * CHIP_PX + 1,) * 2, np.uint8)) > 0
                if any(k and k != i and stats[k][4] * 0.2 > stats[i][4] for k in np.unique(labels[around])):
                    stats[i][4] = 0
        x, y, z = self.to_base(depth)
        things = []
        for i in range(1, n):
            if stats[i][4] < AREA_MIN_PX:
                continue
            on = (labels == i) & np.isfinite(z)
            px, py, pz = x[on], y[on], z[on]
            cx, cy = float((px.min() + px.max()) / 2), float((py.min() + py.max()) / 2)
            if np.median(pz) - self.table_z(cx, cy) > GRIPPER_MM:
                continue  # 사진 아래쪽에 찍히는 우리 그리퍼다
            near = np.isfinite(z) & (np.abs(x - cx) < 60) & (np.abs(y - cy) < 60)  # 바닥까지 포함한 둘레의 모든 점. 가려서 안 보인 곳을 아는 데 쓴다
            things.append({"x": cx, "y": cy, "px": px, "py": py, "ax": x[near], "ay": y[near], "at": np.nonzero(on), "h": pz - self.table_z(cx, cy),
                           "edge": bool((self.blind & (labels == i)).any())})
        return things


def heights(h: np.ndarray) -> tuple[float, float]:
    """(몸통 윗면 높이, 맨 위 높이). 가장 넓은 면을 몸통 윗면으로 본다."""
    top = float(np.percentile(h, 98))
    count, edges = np.histogram(h[h > 0.4 * top], bins=np.arange(0.4 * top, top + 2, 1.0))
    body = float(edges[count.argmax()] + 0.5)
    return float(np.median(h[np.abs(h - body) < 1.5])), top


def measure(name: str, thing: dict) -> dict:
    """부품의 가운데 x, y, 각도 deg, 몸통 윗면 높이 body, 맨 위 높이 top. 믿을 수 없으면 CannotMeasure."""
    if thing["edge"]:
        raise CannotMeasure("부품이 사진 끝이나 그리퍼 가까이에 있어 다 안 보입니다. 가운데로 옮기세요.")
    x, y, h = thing["px"], thing["py"], thing["h"]
    body, top = heights(h)
    got = {"hub": _hub, "stator": _stator, "motor": _motor, "eraser": _eraser}[name](x, y, h, body, top, *([thing["at"]] if name == "eraser" else []))
    return {**got, "name": name, "body": round(body, 1), "top": round(top, 1), "deg": round(turn_deg(0.0, got["deg"], PARTS[name][1]), 2)}


def _circle(x, y, on, side=None):
    circle = vision.fit_circle(x[on], y[on], float(np.ptp(x[on]) / 2), side) if on.sum() > AREA_MIN_PX else None
    if circle is None:
        raise CannotMeasure("둥근 몸통을 찾지 못했습니다. 부품 종류와 윗면이 위인지 보세요.")
    return circle


def _hub(x, y, h, body, top) -> dict:
    cx, cy, r = _circle(x, y, np.abs(h - body) < 2)
    dx, dy = x - cx, y - cy
    d = np.hypot(dx, dy)
    slot = (h < body - 3) & (h > 0.3 * body) & (d < r - 1.5) & (d > 0.35 * r)  # 옆면과 가운데 축 구멍을 뺀다
    if slot.mean() < 0.05:
        raise CannotMeasure("윗면에서 홈을 찾지 못했습니다. 홈이 위로 오게 놓으세요.")
    value, vector = np.linalg.eigh(np.cov(np.vstack([dx[slot], dy[slot]])))
    if value[1] < 4 * value[0]:
        raise CannotMeasure("홈 방향이 뚜렷하지 않습니다.")
    return {"x": cx, "y": cy, "deg": math.degrees(math.atan2(vector[1, 1], vector[0, 1]))}


def _stator(x, y, h, body, top) -> dict:
    mark = h > max(top - 2, body + 4)
    if not 0.01 < mark.mean() < 0.3:
        raise CannotMeasure("몸통 위로 솟은 단자대를 찾지 못했습니다.")
    side = float(np.median(x[mark])), float(np.median(y[mark]))
    cx, cy, r = _circle(x, y, np.abs(h - body) < 2, side)
    mx, my = float(x[mark].mean() - cx), float(y[mark].mean() - cy)
    if not 0.4 * r < math.hypot(mx, my) < 1.3 * r:
        raise CannotMeasure("단자대 자리가 맞지 않습니다.")
    return {"x": cx, "y": cy, "deg": math.degrees(math.atan2(my, mx))}


def _motor(x, y, h, body, top) -> dict:
    face = np.abs(h - body) < 2
    (cx, cy), (a, b), deg = cv2.minAreaRect(np.c_[x[face], y[face]].astype(np.float32))
    if min(a, b) < 0.85 * max(a, b):
        raise CannotMeasure(f"윗면이 정사각형이 아닙니다 ({a:.0f} x {b:.0f} mm).")
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    u, v, half = c * (x - cx) + s * (y - cy), -s * (x - cx) + c * (y - cy), (a + b) / 4
    low = h < body - 4
    out = [low & (u > half + 3), low & (v > half + 3), low & (u < -half - 3), low & (v < -half - 3)]
    size = [int(o.sum()) for o in out]
    k = int(np.argmax(size))
    if size[k] < 300 or size[k] < 3 * sorted(size)[-2]:
        raise CannotMeasure("옆으로 나온 커넥터를 찾지 못했습니다. 전선이 부품을 덮지 않게 하세요.")
    return {"x": cx, "y": cy, "deg": deg + 90 * k, "side_h": round(float(np.percentile(h[out[k]], 95)), 1)}


def _eraser(x, y, h, body, top, at) -> dict:
    # 검은 옆면은 깊이가 드문드문 찍혀 크기를 부풀린다. 윗면만 남기고 흩어진 점을 지운 뒤 잰다. 기울어 놓였으면 전체를 쓴다
    v, u = at[0] - at[0].min(), at[1] - at[1].min()
    for on in (np.abs(h - body) < 3, h > 0.3 * top):
        face = np.zeros((v.max() + 1, u.max() + 1), np.uint8)
        face[v[on], u[on]] = 1
        face = cv2.morphologyEx(cv2.morphologyEx(face, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(face)
        if len(stats) < 2:
            continue
        on = on & (labels[v, u] == 1 + int(np.argmax(stats[1:, 4])))
        (cx, cy), (a, b), deg = cv2.minAreaRect(np.c_[x[on], y[on]].astype(np.float32))
        if on.sum() > 0.5 * len(h) and max(a, b) >= 1.2 * min(a, b):
            break
    else:
        raise CannotMeasure(f"긴 변을 알 수 없습니다 (높이 {top:.0f} mm). 넘어지지 않았는지 보세요.")
    return {"x": cx, "y": cy, "deg": deg if a >= b else deg + 90}
