"""연습용 가짜 작업대. 실제 빈 작업대 사진 위에 부품 모양을 얹어 깊이 사진을 만든다. 로봇과 카메라 없이 align.py를 끝까지 돌려 본다.

그리퍼가 닫히면 가장 가까운 부품이 붙고, 손목이 돈 만큼 같이 돌고, 열리면 그 자리에 놓인다.
놓을 때 미끄러지는 각도(slip)를 일부러 넣어 재시도와 빼기를 볼 수 있다.
"""

import math

import numpy as np

import vision

GRAB_MM = 8.0  # 그리퍼 가운데가 부품에서 이보다 멀면 못 집은 것으로 본다


def height(kind: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """부품 가운데 기준 (x, y)에서 윗면 높이(mm). 치수는 tmed_stator.step, oldham_disc.step에서 쟀다."""
    r, h = np.hypot(x, y), np.zeros_like(x)
    if kind == "tmed_stator":
        for a in (0, 120, 240):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            h[np.hypot(x - 22.5 * c, y - 22.5 * s) < 4] = 5
        h[(r > 13) & (r < 20)] = 26
        h[(x > 13.2) & (x < 18.7) & (np.abs(y) < 7)] = 36
    elif kind == "eraser":
        h[(np.abs(x) < 36) & (np.abs(y) < 24)] = 36  # 조가 찍은 지우개 사진에서 쟀다
    elif kind == "motor":  # stepper_motor.step에서 쟀다
        h[(x > 19) & (x < 26) & (np.abs(y) < 8)] = 10
        h[(np.maximum(np.abs(x), np.abs(y)) < 20) & (np.abs(x) + np.abs(y) < 36.5)] = 34
        h[r < 11] = 36
        h[r < 2.5] = 50
    elif kind == "oldham_disc":
        h[r < 20] = 30
        h[(r < 20) & (np.abs(y) < 5)] = 22
        h[r < 4] = 0
    elif kind == "unregistered_sample":  # 참조 형상 없이 잡아 보는 모서리 한쪽이 잘린 블록
        h[(np.abs(x) <= 27) & (np.abs(y) <= 23) & (x + y < 42)] = 14
    else:  # 모르는 물건: 네모난 나무토막
        h[(np.abs(x) < 24) & (np.abs(y) < 13)] = 20
    return h


class World:
    def __init__(self, floor: np.ndarray, cam: vision.Camera, offset: tuple[float, float], seed: int) -> None:
        self.floor, self.cam, self.offset = floor, cam, offset
        self.rng = np.random.default_rng(seed)
        self.items: list[dict] = []
        self.held: dict | None = None

    def fill(self, kind: str) -> None:
        """트레이에 부품 5개와 모르는 물건 1개를 아무 각도로 놓는다."""
        if kind == "eraser":
            for x in (225.0, 365.0):
                self.items.append({"kind": kind, "x": x, "y": -215.0, "deg": float(self.rng.uniform(-90, 90)), "slip": [0.5]})
            return
        slips = [[0.6], [9.0, 0.9], [-0.4], None, [8.0, -5.1, 6.2], [0.8]]  # 부품마다 놓을 때 미끄러지는 각도
        spots = [(x, y) for x in (242.5, 322.5) for y in (-250.0, -170.0, -90.0)]
        for (x, y), slip in zip(spots, slips):
            dx, dy = self.rng.uniform(-4, 4, 2)
            self.items.append({"kind": kind if slip else "unknown", "x": x + dx, "y": y + dy, "deg": float(self.rng.uniform(-180, 180)), "slip": list(slip or [0.0])})

    def shoot(self) -> tuple[np.ndarray, np.ndarray]:
        """(컬러, 깊이). 픽셀마다 카메라에서 나간 선이 부품에 처음 닿는 거리를 구한다."""
        cam, k, t = self.cam, self.cam.k, self.cam.t
        depth = self.floor.astype(float).copy()
        color = np.full((*depth.shape, 3), (178, 172, 165), np.uint8)
        for o in self.items:
            u0, v0 = cam.to_pixel(o["x"], o["y"], cam.table_z(o["x"], o["y"]) + 15)
            w = 160 if o["kind"] in ("eraser", "motor") else 130
            us, vs = np.arange(max(0, u0 - w), min(depth.shape[1], u0 + w)), np.arange(max(0, v0 - w), min(depth.shape[0], v0 + w))
            if not (us.size and vs.size):
                continue
            u, v = np.meshgrid(us, vs)
            ray = np.stack([(u - k["cx"]) / k["fx"], (v - k["cy"]) / k["fy"], np.ones(u.shape)], -1) @ t[:3, :3].T  # 깊이 1 mm당 움직임
            hit = np.full(u.shape, np.nan)
            c, s = math.cos(math.radians(o["deg"])), math.sin(math.radians(o["deg"]))
            top = cam.table_z(o["x"], o["y"])
            for level in np.arange(51.0, 0.4, -0.25):  # 위에서부터 내려가며 처음 닿는 높이를 찾는다
                d = (top + level - t[2, 3]) / ray[..., 2]
                x, y = t[0, 3] + d * ray[..., 0] - o["x"], t[1, 3] + d * ray[..., 1] - o["y"]
                on = np.isnan(hit) & (height(o["kind"], c * x + s * y, -s * x + c * y) >= level)
                hit[on] = d[on]
            cut, on = np.s_[vs[0]:vs[-1] + 1, us[0]:us[-1] + 1], np.isfinite(hit)
            depth[cut] = np.where(on, hit, depth[cut])
            level = np.nan_to_num((t[2, 3] + hit * ray[..., 2]) - top)
            tint = {"tmed_stator": (150, 140, 130), "oldham_disc": (190, 110, 50), "eraser": (150, 40, 30), "motor": (150, 110, 60)}.get(o["kind"], (60, 130, 190))
            color[cut][on] = np.clip(np.array(tint) * (0.55 + 0.45 * level[on, None] / 36), 0, 255).astype(np.uint8)
        depth += self.rng.normal(0, 0.15, depth.shape)                      # 카메라 떨림
        depth[self.rng.random(depth.shape) < 0.01] = np.nan                 # 군데군데 빈 픽셀
        return color, depth.astype(np.float32)

    def _true(self, tip) -> tuple[float, float]:
        """로봇에 보낸 손가락 끝 좌표 → 사진 좌표. D6 보정(offset)만큼 다르다."""
        return tip.x_mm - self.offset[0], tip.y_mm - self.offset[1]

    def grip(self, tip) -> None:
        x, y = self._true(tip)
        near = min(self.items, key=lambda o: math.dist((o["x"], o["y"]), (x, y)), default=None)
        if near and math.dist((near["x"], near["y"]), (x, y)) < (20.0 if near["kind"] in ("eraser", "motor") else GRAB_MM):  # 네모난 것은 가운데를 비켜 잡는다
            self.held = near
            self.items.remove(near)
            near["rz"], near["from"] = tip.rotation_deg[2], (near["x"] - x, near["y"] - y)

    def release(self, tip) -> None:
        if self.held is None:
            return
        o, self.held = self.held, None
        x, y = self._true(tip)
        slip = o["slip"].pop(0) if len(o["slip"]) > 1 else o["slip"][0]
        turn, (dx, dy) = tip.rotation_deg[2] - o.pop("rz"), o.pop("from")
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        self.items.append({**o, "x": x + c * dx - s * dy, "y": y + s * dx + c * dy, "deg": o["deg"] + turn + slip})

    def clear(self, x: float, y: float, r: float = 30.0) -> None:
        """벨트가 한 칸 가거나 통에 떨어져 그 자리에서 사라진다."""
        x, y = x - self.offset[0], y - self.offset[1]
        self.items = [o for o in self.items if math.dist((o["x"], o["y"]), (x, y)) > r]
