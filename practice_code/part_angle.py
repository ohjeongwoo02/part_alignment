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
TRAY_BOX = (283.0, -209.4, 90.0, -97.4)  # 트레이가 놓이는 자리: 가운데 X, Y, 한 변의 절반(mm), 돌아간 각도. 트레이를 옮기면 고친다
TRAY_MM = (1.2, 6.0)       # 넓은 면이 작업대보다 이만큼 높으면 납작한 트레이로 본다
TRAY_MIN_PX = 60000        # 트레이로 볼 가장 작은 넓이
CHIP_MIN_PX = 200         # 이보다 작은 조각은 잡음이다
LEAN_MAX_DEG = 1.0          # 카메라가 이보다 기울었으면 되돌리지 않고 멈춘다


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
        self.t0 = self.t.copy()  # 빈 작업대를 찍었을 때의 카메라 자세
        self.plane = None        # 작업대 면. floor_z가 처음 부를 때 구한다
        self.tray, self.tray_mm = None, 0.0  # 납작한 트레이의 자리와 두께. 사진마다 다시 잰다
        self.lean = 0.0          # 지금 카메라가 그때보다 기운 각도(°)
        self.floor = vision.read_depth(code / "D5" / "captures" / "floor_depth.tiff").astype(float)
        self.floor[~(self.floor > 0)] = np.nan
        self.fx, self.fy, self.fz = self.to_base(self.floor)
        none = cv2.copyMakeBorder((~np.isfinite(self.floor)).astype(np.uint8), 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=1)
        none = cv2.morphologyEx(none, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8))  # 작은 구멍은 잡음이라 뺀다
        self.blind = cv2.dilate(none, np.ones((2 * EDGE_PX + 1,) * 2, np.uint8))[30:-30, 30:-30] > 0

    def level(self, depth: np.ndarray) -> np.ndarray:
        """카메라가 빈 작업대를 찍을 때보다 조금 기울었으면 그만큼 되돌린다. 되돌린 뒤의 높이 차이(floor - depth)를 돌려준다.

        카메라가 0.4°만 기울어도 517 mm 아래 작업대에서는 자리가 3 mm 넘게 어긋난다(12/30). 물건이 없는 곳의 바닥 면이 빈 작업대 사진의 면과 겹치게 돌린다."""
        self.t, self.lean = self.t0.copy(), 0.0
        rise = self.floor - depth
        v, u = np.nonzero(np.abs(rise) < 6)
        if len(u) < 100000:
            return rise
        u, v = u[::7], v[::7]
        rays = np.c_[(u - self.k["cx"]) / self.k["fx"], (v - self.k["cy"]) / self.k["fy"], np.ones(len(u))]
        now, was, keep = rays * depth[v, u][:, None], rays * self.floor[v, u][:, None], np.ones(len(u), bool)

        def plane(p: np.ndarray) -> np.ndarray:  # z = ax + by + c의 위쪽 방향과 카메라에서 면까지 거리
            a, b, c = np.linalg.lstsq(np.c_[p[:, :2], np.ones(len(p))], p[:, 2], rcond=None)[0]
            size = math.sqrt(a * a + b * b + 1)
            return np.array([a, b, -1]) / size, float(c / size)

        use = self.off_tray(u, v, rise[v, u])
        keep = use
        for _ in range(4):
            (n1, d1), (n0, d0) = plane(now[keep]), plane(was[keep])
            turn = cv2.Rodrigues(np.cross(n1, n0))[0]
            off = (now @ turn.T + n0 * (d1 - d0) - was) @ n0
            keep = use & (np.abs(off) < 1.2)
            if keep.sum() < 10000:
                return rise
        lean = math.degrees(math.asin(min(1.0, float(np.linalg.norm(np.cross(n1, n0))))))
        if lean > LEAN_MAX_DEG:
            raise CannotMeasure(f"카메라가 빈 작업대 사진을 찍을 때보다 {lean:.1f}° 기울었습니다. 카메라 나사와 촬영 자세를 보고, 작업대를 비운 뒤 code/D5의 python 1_capture_scene.py new로 다시 찍으세요.")
        fix = np.eye(4)
        fix[:3, :3], fix[:3, 3] = turn, n0 * (d1 - d0)
        self.t, self.lean = self.t0 @ fix, lean
        y, x = np.mgrid[: depth.shape[0], : depth.shape[1]]
        z = depth * (turn[2, 0] * (x - self.k["cx"]) / self.k["fx"] + turn[2, 1] * (y - self.k["cy"]) / self.k["fy"] + turn[2, 2]) + n0[2] * (d1 - d0)
        return self.floor - z

    def table_z(self, x: float, y: float) -> float:
        """빈 작업대 사진에서 (x, y) 둘레 15 mm의 높이. 벨트 위면 벨트 윗면 높이다."""
        near = np.hypot(self.fx - x, self.fy - y) < 15
        if near.sum() < 100:
            raise CannotMeasure(f"X {x:.0f} Y {y:.0f}은 빈 작업대 사진에 안 보이는 자리입니다. 카메라에 보이는 자리로 옮기세요.")
        return float(np.median(self.fz[near]))

    def off_tray(self, u: np.ndarray, v: np.ndarray, high: np.ndarray) -> np.ndarray:
        """기울기를 잴 때 쓸 점들. 트레이 자리(TRAY_BOX)가 둘레보다 솟아 있으면 트레이가 깔린 것이니 그 자리를 빼고 작업대만 쓴다. 아니면 전부."""
        x0, y0, half, deg = TRAY_BOX
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        dx, dy = self.fx[v, u] - x0, self.fy[v, u] - y0
        inside = (np.abs(c * dx + s * dy) < half + 12) & (np.abs(-s * dx + c * dy) < half + 12)
        if (~inside).sum() < 30000 or inside.sum() < 5000:
            return np.ones(len(u), bool)
        p, use = np.c_[u / 640, v / 640, np.ones(len(u))], ~inside
        for _ in range(4):  # 트레이 바깥 작업대의 면
            m = np.linalg.lstsq(p[use], high[use], rcond=None)[0]
            use = ~inside & (np.abs(high - p @ m) < 1.0)
        return ~inside if np.median((high - p @ m)[inside]) > TRAY_MM[0] else np.ones(len(u), bool)

    def find_tray(self, rise: np.ndarray) -> np.ndarray:
        """물건 밑에 깔린 납작한 트레이를 찾아 두께(self.tray_mm)와 자리(self.tray)를 적고, 그 두께를 뺀 높이를 돌려준다. 미리 재 두지 않는다."""
        self.tray, self.tray_mm = None, 0.0
        flat = ((rise > TRAY_MM[0]) & (rise < TRAY_MM[1])).astype(np.uint8)
        flat = cv2.morphologyEx(cv2.morphologyEx(flat, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)), cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))  # 칸막이로 끊긴 칸들을 잇는다
        _, labels, stats, _ = cv2.connectedComponentsWithStats(flat)
        if len(stats) < 2 or stats[1:, 4].max() < TRAY_MIN_PX:
            return rise
        big = labels == 1 + int(np.argmax(stats[1:, 4]))
        edge = cv2.convexHull(np.argwhere(big)[:, ::-1].astype(np.int32))
        area = np.zeros(rise.shape, np.uint8)
        cv2.fillConvexPoly(area, edge, 1)
        area = cv2.dilate(area, np.ones((31, 31), np.uint8))  # 맨 바깥 테두리까지 트레이로 친다
        self.tray, self.tray_mm = area > 0, float(np.median(rise[big & (rise > TRAY_MM[0]) & (rise < TRAY_MM[1])]))
        return np.where(self.tray, rise - self.tray_mm, rise)

    def lift(self, x: float, y: float) -> float:
        """(x, y)에 깔린 트레이의 두께. 없으면 0."""
        if self.tray is None:
            return 0.0
        u, v = self.to_pixel(x, y, self.floor_z(x, y))
        return self.tray_mm if 0 <= u < self.tray.shape[1] and 0 <= v < self.tray.shape[0] and self.tray[int(v), int(u)] else 0.0

    def under(self, x: float, y: float) -> float:
        """물건 아래 바닥 높이. 사진 끝에 걸친 물건은 가운데가 사진 밖일 수 있다. 그때는 평평한 면으로 본다."""
        try:
            return self.table_z(x, y) + self.lift(x, y)
        except CannotMeasure:
            return self.floor_z(x, y) + self.lift(x, y)

    def floor_z(self, x: float, y: float) -> float:
        """작업대를 평평한 면으로 보고 구한 높이. 빈 작업대 사진에 안 보이던 자리(그리퍼 그림자)에도 쓴다."""
        if self.plane is None:
            ok = np.isfinite(self.fz)
            a, b, use = np.c_[self.fx[ok], self.fy[ok], np.ones(ok.sum())][::50], self.fz[ok][::50], slice(None)
            for _ in range(4):
                self.plane = np.linalg.lstsq(a[use], b[use], rcond=None)[0]
                use = np.abs(b - a @ self.plane) < 2.0
        return float(self.plane @ (x, y, 1.0))

    def find(self, depth: np.ndarray) -> list[dict]:
        """물건마다 점들(x, y, h)과 가운데. h는 바닥에서 잰 높이(mm)."""
        depth = np.where(depth > 0, depth, np.nan).astype(float)
        rise = self.level(depth)
        # 물건은 솟기만 한다. 사진 대부분을 차지하는 빈 곳의 차이가 0이 아니면 로봇이나 카메라, 작업대가 움직인 것이다
        off = float(np.nanmedian(rise[np.abs(rise) < 80]))
        if abs(off) > FLOOR_TOL_MM:
            raise CannotMeasure(f"빈 작업대 사진과 지금 작업대 높이가 {abs(off):.0f} mm 다릅니다. 촬영 자세에서 작업대를 비우고 code/D5의 python 1_capture_scene.py new로 다시 찍으세요.")
        rise = self.find_tray(rise)
        up = cv2.morphologyEx((np.nan_to_num(rise) > RISE_MM).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(up)
        # 검고 번들거리는 옆면은 깊이가 튀어 몸통에서 떨어진 조각으로 보인다. 큰 물건 바로 옆의 작은 조각은 다른 물건으로 세지 않는다
        # 다만 높이가 고른 조각은 몸통에 가려 끊겨 보이는 진짜 부분(모터 커넥터)이라 큰 물건에 붙인다. 버리면 커넥터가 반대쪽에 숨었다고 잘못 안다(12/30)
        for i in range(1, n):
            if stats[i][4] >= CHIP_MIN_PX:
                around = cv2.dilate((labels == i).astype(np.uint8), np.ones((2 * CHIP_PX + 1,) * 2, np.uint8)) > 0
                big = [k for k in np.unique(labels[around]) if k and k != i and stats[k][4] * 0.2 > stats[i][4]]
                if big:
                    tall = rise[labels == i]
                    if np.nanpercentile(tall, 90) - np.nanpercentile(tall, 10) < 4:
                        labels[labels == i] = max(big, key=lambda k: stats[k][4])
                    stats[i][4] = 0
        lost = (up > 0) & (stats[labels, 4] < AREA_MIN_PX)  # 솟아 있는데 어느 물건에도 못 붙인 곳. 빈 바닥이라고 하지 않고 모르는 곳으로 둔다
        lost = cv2.dilate(lost.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        x, y, z = self.to_base(depth)
        things = []
        for i in range(1, n):
            if stats[i][4] < AREA_MIN_PX:
                continue
            on = (labels == i) & np.isfinite(z)
            px, py, pz = x[on], y[on], z[on]
            cx, cy = float((px.min() + px.max()) / 2), float((py.min() + py.max()) / 2)
            if np.median(pz) - self.under(cx, cy) > GRIPPER_MM:
                continue  # 사진 아래쪽에 찍히는 우리 그리퍼다
            near = np.isfinite(z) & (np.abs(x - cx) < 60) & (np.abs(y - cy) < 60) & (~lost | on)  # 바닥까지 포함한 둘레의 모든 점. 가려서 안 보인 곳을 아는 데 쓴다
            things.append({"x": cx, "y": cy, "px": px, "py": py, "ax": x[near], "ay": y[near], "at": np.nonzero(on), "h": pz - self.under(cx, cy),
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
