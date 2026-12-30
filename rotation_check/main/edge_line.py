"""윤곽의 곧은 선으로 방향을 잰다. 윗면에 홈이나 돌기가 없는 박스, 육각기둥 같은 부품에 쓴다. tray_angle.py가 부른다.

- 위에서 본 볼록한 테두리를 구하고, 방향마다 가운데에서 테두리까지의 거리(폭 곡선)를 낸다. 등록한 곡선을 돌려 가며 겹쳐 돌아간 각도를 정한다
- 각도는 고른 선과 직각인 바깥쪽 방향이다. 선은 이 방향을 정하는 데만 쓰고, 재는 것은 테두리 전체로 한다. 그래서 선 하나가 덜 보여도 덜 흔들린다
- 육각기둥은 60°, 정사각형은 90°, 직사각형은 180° 돌려도 같은 모양이라 그만큼 돌아간 것은 구분하지 못한다. 완전히 같은 모양이면 놓은 결과도 같다
- 볼록한 테두리만 보므로 옆면의 오목한 홈은 못 본다. 둥근 부품은 곧은 선이 없어 쓸 수 없다
"""

import math

import cv2
import numpy as np

from compare_angle import GRID, HALF, LOW_MM, STEPS, wrap

BAND_MM = 0.6  # 선에서 이만큼 안쪽까지를 한 선으로 본다
LINE_MIN_MM = 8.0  # 이보다 짧은 선은 쓰지 않는다
CLICK_MM = 6.0  # 누른 자리에서 선까지
SAME_MM = 0.9  # 돌린 폭 곡선의 차이가 이보다 작으면 같은 모양으로 본다
OFF_MM = 1.0  # 등록한 것과 이보다 다르면 다른 부품이거나 일부가 가려진 것이다
RIVAL_MM = 0.3  # 두 번째로 잘 맞는 방향과 차이가 이보다 작으면 정하지 않는다
TURN = np.arange(STEPS) * 2 * math.pi / STEPS
DIRS = np.stack([np.cos(TURN), np.sin(TURN)])


def hull(part: dict, cut: float) -> dict | None:
    """cut보다 높은 곳의 볼록한 테두리. c는 가운데(mm, part["mid"] 기준), p는 가운데에서 잰 꼭짓점, wide는 방향마다 테두리까지의 거리."""
    m = (part["low"] > cut).astype(np.uint8)
    cv2.drawContours(m, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, cv2.FILLED)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)))  # 옆면의 흩어진 점을 지운다
    if len(stats) < 2 or stats[1:, 4].max() < 200:
        return None
    ys, xs = np.nonzero(labels == 1 + int(stats[1:, 4].argmax()))
    p = cv2.convexHull(np.c_[xs, ys].astype(np.int32))[:, 0].astype(np.float32)
    q = cv2.moments(p)
    if q["m00"] <= 0:
        return None
    c = np.array([q["m10"], q["m01"]]) / q["m00"]
    p = (p - c) * GRID
    return {"c": (c - HALF) * GRID, "p": p, "wide": (p @ DIRS).max(0)}


def still(wide: np.ndarray) -> np.ndarray:
    """가운데가 조금 밀린 영향(한 바퀴에 한 번 오르내리는 성분)을 뺀 폭 곡선."""
    f = np.fft.rfft(wide)
    f[1] = 0
    return np.fft.irfft(f, STEPS)


def apart(ref: np.ndarray, new: np.ndarray) -> np.ndarray:
    """기준을 0.5°씩 돌리며 낸 두 곡선의 차이(mm, 제곱평균)."""
    both = np.fft.irfft(np.conj(np.fft.rfft(ref)) * np.fft.rfft(new), STEPS)
    return np.sqrt(np.maximum((ref**2).mean() + (new**2).mean() - 2 * both / STEPS, 0))


def lines(edge: dict) -> list[dict]:
    """테두리의 곧은 선들 {deg: 바깥쪽 직각 방향, off: 가운데에서 거리, a~b: 선을 따라 잰 시작과 끝, long}."""
    p = edge["p"]
    q = np.vstack([p, p[:1]])
    dense = np.vstack([a + (b - a) * np.linspace(0, 1, max(2, int(np.hypot(*(b - a)) / 0.2)), endpoint=False)[:, None] for a, b in zip(q, q[1:])])
    along = dense @ np.stack([-DIRS[1], DIRS[0]])
    near = dense @ DIRS > edge["wide"] - BAND_MM
    low, high = np.where(near, along, np.inf).min(0), np.where(near, along, -np.inf).max(0)
    size, out = high - low, []
    for i in np.argsort(-size):
        # 둥근 테두리도 이 띠 안에서는 짧은 선처럼 보인다. 그 길이보다 뚜렷이 길어야 곧은 선이다
        if size[i] < max(LINE_MIN_MM, 1.4 * 2 * math.sqrt(2 * BAND_MM * edge["wide"][i])):
            continue
        deg = i * 360 / STEPS
        if any(abs(wrap(deg - o["deg"])) < 12 for o in out):
            continue
        mid = near[:, i] & (np.abs(along[:, i] - (low[i] + high[i]) / 2) < 0.4 * size[i])  # 모서리가 둥글 수 있어 가운데 80%로 맞춘다
        slope = np.polyfit(along[mid, i], (dense @ DIRS[:, i])[mid], 1)[0]
        out.append({"deg": float(wrap(deg - math.degrees(math.atan(slope)))), "off": float(edge["wide"][i]), "a": float(low[i]), "b": float(high[i]), "long": float(size[i])})
    return out


def register_edge(part: dict, sx: int, sy: int) -> dict:
    """누른 자리에서 가장 가까운 테두리 선을 기준으로. 쓸 수 없으면 ValueError."""
    around = part["low"][max(0, sy - 6) : sy + 7, max(0, sx - 6) : sx + 7]
    cut = max(LOW_MM, 0.6 * float(around.max(initial=0.0)))
    edge = hull(part, cut)
    if edge is None:
        raise ValueError("누른 자리에 부품이 없습니다. 부품의 옆선 가까이를 누르세요.")
    at, best = (np.array([sx, sy]) - HALF) * GRID - edge["c"], None
    found = lines(edge)
    for line in found:
        a = math.radians(line["deg"])
        out, side = at @ (math.cos(a), math.sin(a)) - line["off"], at @ (-math.sin(a), math.cos(a))
        far = math.hypot(out, max(line["a"] - side, side - line["b"], 0))
        if best is None or far < best[0]:
            best = far, line
    if best is None:
        raise ValueError(f"곧은 선이 없습니다. 둥근 부품이거나 선이 {LINE_MIN_MM:.0f} mm보다 짧습니다. 「선으로 재기」를 끄고 면을 고르세요.")
    if best[0] > CLICK_MM:
        raise ValueError("선에서 너무 멉니다. 부품을 위에서 본 바깥 테두리의 곧은 선 위를 누르세요.")
    line, wide = best[1], still(edge["wide"])
    period = next((360.0 / n for n in (6, 4, 3, 2) if np.sqrt(np.mean((wide - np.roll(wide, STEPS // n)) ** 2)) < SAME_MM), 360.0)
    ys, xs = np.mgrid[: part["low"].shape[0], : part["low"].shape[1]]
    x, y, a = (xs - HALF) * GRID - edge["c"][0], (ys - HALF) * GRID - edge["c"][1], math.radians(line["deg"])
    side = y * math.cos(a) - x * math.sin(a)
    cells = (np.abs(x * math.cos(a) + y * math.sin(a) - line["off"]) < 1.5) & (side > line["a"]) & (side < line["b"]) & (part["low"] > LOW_MM)
    return {"cut": cut, "gap": 0.0, "dir": line["deg"], "period": period, "face_z": float(around.max()), "area": 0.0, "edge": line["long"], "wide": wide, "cells": cells}


def measure_edge(reg: dict, part: dict, out: dict) -> dict:
    edge = hull(part, reg["cut"])
    if edge is None:
        return out | {"why": "부품의 테두리를 찾지 못했습니다"}
    out |= {"x_mm": float(part["mid"][0] + edge["c"][0]), "y_mm": float(part["mid"][1] + edge["c"][1])}
    now = still(edge["wide"])
    off = apart(reg["wide"], now)
    i = int(off.argmin())
    out |= {"score": float(np.clip(np.corrcoef(np.roll(reg["wide"], i), now)[0, 1], 0, 1))}
    if off[i] > OFF_MM:
        return out | {"why": f"테두리가 등록한 것과 {off[i]:.1f} mm 다릅니다(기준 {OFF_MM:.1f} mm). 일부가 가려졌거나 다른 부품입니다", "differs": bool(off[i] > 3)}
    low, mid, high = off[i - 1] ** 2, off[i] ** 2, off[(i + 1) % STEPS] ** 2
    bend = low - 2 * mid + high
    turn = (i + (0.5 * (low - high) / bend if bend > 0 else 0.0)) * 360 / STEPS
    far = np.abs(wrap(np.arange(STEPS) * 360 / STEPS - turn, reg["period"])) > min(10, reg["period"] / 4)
    if off[far & (off <= np.roll(off, 1)) & (off <= np.roll(off, -1))].min(initial=np.inf) - off[i] < RIVAL_MM:
        return out | {"why": "비슷하게 맞는 방향이 둘이라 정할 수 없습니다"}
    return out | {"deg": float(wrap(reg["dir"] + turn, reg["period"]))}
