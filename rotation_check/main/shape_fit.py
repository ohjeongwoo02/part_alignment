"""부품 모양 전체를 돌려 가며 겹쳐 보고 무엇인지, 몇 도인지 알아본다. 겹쳐 보는 계산은 practice_code의 anypart.py를 그대로 쓴다.

- 등록은 바른 방향으로 놓은 부품의 높이 지도 한 장이다. 어느 각도로 놓여 있어도 같은 지도를 돌려 맞춘다
- 고정자, 올덤, 스텝모터는 shapes/이름.npz에 미리 들어 있다. 앞이 각도기 0°(사진 오른쪽)를 볼 때가 기준이다
- 고른 부품과 잘 안 맞으면 다른 부품과도 겹쳐 봐서, 다른 부품인지 모르는 물건인지 잘 안 보이는 것인지 나눈다
"""

import math
from pathlib import Path

import cv2
import numpy as np

import anypart as A
from compare_angle import GRID, HALF, wrap

SHAPES = Path(__file__).resolve().parent / "shapes"
SURE = 0.16  # 고른 부품과의 차이가 이보다 작으면 다른 부품과 겹쳐 보지 않는다
WIDE_COST = 0.36  # 비스듬히 보이는 칸의 부품은 차이가 조금 크다. 다른 부품들보다 0.2 넘게 잘 맞고 앞이 뚜렷할 때만 여기까지 믿는다
LEVEL_MM = 2.0  # 트레이가 휘거나 사진이 기울면 부품 전체가 이만큼까지 높거나 낮게 나온다. 가장 넓은 면의 높이를 맞춘 뒤 겹쳐 본다
OTHER_COST = 0.42  # 가장 닮은 부품과도 이만큼 다르면 모르는 물건이다. 그 아래는 아는 부품이 잘 안 보인 것일 수 있다(practice_code/basket.py와 같은 값)


def _body(m: np.ndarray) -> float:
    """가장 넓은 면의 높이."""
    count, edge = np.histogram(m[m > A.LOW_MM + 2], bins=np.arange(A.LOW_MM + 2, 80, 0.5))
    near = np.convolve(count, np.ones(3), "same")
    return float(edge[near.argmax()] + 0.25) if len(count) and count.any() else 0.0


def _resize(m: np.ndarray, how: int) -> np.ndarray:
    """GRID 칸의 지도를 anypart의 칸 크기로. 가운데 칸은 가운데 칸으로 간다."""
    s = GRID / A.CELL_MM
    return cv2.warpAffine(m.astype(np.float32), np.array([[s, 0, A.HALF - HALF * s], [0, s, A.HALF - HALF * s]]), (2 * A.HALF, 2 * A.HALF), flags=how)


def maps(part: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """(가운데로 옮긴 높이 지도, 보인 칸, 넉넉히 줄인 보인 칸, 가운데의 dx, dy mm). dx, dy는 part["mid"]에서 잰다."""
    low = _resize(part["low"], cv2.INTER_NEAREST)
    known = _resize(part["seen"], cv2.INTER_NEAREST) > 0
    i, j = np.nonzero(low > A.LOW_MM)
    dx, dy = float(j.mean() - A.HALF) * A.CELL_MM, float(i.mean() - A.HALF) * A.CELL_MM
    move = np.array([[1, 0, -dx / A.CELL_MM], [0, 1, -dy / A.CELL_MM]])
    shift = lambda m, how: cv2.warpAffine(m.astype(np.float32), move, m.shape[::-1], flags=how)
    seen, known = np.where(shift(low, cv2.INTER_LINEAR) > 0, shift(low, cv2.INTER_LINEAR), 0).astype(np.float32), shift(known, cv2.INTER_NEAREST) > 0
    return seen, known, cv2.erode(known.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, dx, dy


def compare(view: tuple, ref: np.ndarray, period: float) -> dict:
    """한 부품과 겹쳐 본 차이(cost), 각도(deg), 자리(x, y), 다음으로 그럴듯한 방향보다 잘 맞는 정도(lead)."""
    seen, known, clear, cx, cy = view
    seen = np.where(seen > A.LOW_MM, seen + np.clip(_body(ref) - _body(seen), -LEVEL_MM, LEVEL_MM), seen).astype(np.float32)
    i, j = np.nonzero(ref > A.LOW_MM)
    off = np.array([(A.HALF - j.mean()) * A.CELL_MM, (A.HALF - i.mean()) * A.CELL_MM])
    centred = A.turned(ref, 0.0, *off)
    c, deg, dx, dy, lead = A.fit(A.soft(seen), A.soft(centred), period, clear)
    if c < WIDE_COST:
        deg = A.sharpen(seen, centred, deg, dx, dy, known)
    a = math.radians(deg)
    return {"cost": c, "lead": lead, "deg": deg, "x": cx + dx + math.cos(a) * off[0] - math.sin(a) * off[1], "y": cy + dy + math.sin(a) * off[0] + math.cos(a) * off[1]}


def measure(reg: dict, part: dict, out: dict) -> dict:
    """tray_angle.measure의 결과와 같은 모양. deg는 등록한 앞이 향하는 각도다."""
    view = maps(part)
    mine = compare(view, reg["shape"], reg["period"])
    out |= {"score": max(0.0, 1 - mine["cost"])}
    table, name = {}, None
    if mine["cost"] > SURE:
        table = {n: compare(view, r["shape"], r["period"])["cost"] for n, r in reg.get("rivals", {}).items()}
        name = min(table, key=table.get, default=None)
        if name and table[name] < mine["cost"] - A.GAP_MIN and table[name] <= A.COST_MAX:
            return out | {"why": f"등록한 부품이 아니라 {name}(으)로 보입니다", "differs": True, "seems": name, "like": float(1 - table[name])}
        near = min([mine["cost"], *table.values()])
        clear = mine["cost"] < WIDE_COST and mine["lead"] > 2 * A.TURN_GAP_MM and min(table.values(), default=1.0) > mine["cost"] + 0.2
        if mine["cost"] > A.COST_MAX and not clear:
            if near > OTHER_COST:
                return out | {"why": f"모르는 물건입니다(등록한 모양과 {(1 - mine['cost']) * 100:.0f}% 맞음)", "differs": True}
            return out | {"why": f"등록한 모양과 {(1 - mine['cost']) * 100:.0f}%만 맞습니다. 다른 물건에 가렸거나 붙어 있을 수 있습니다"}
        if name and table[name] < mine["cost"] + A.GAP_MIN:
            return out | {"why": f"{name}와(과) 비슷해 정할 수 없습니다"}
    out |= {"x_mm": float(part["mid"][0] + mine["x"]), "y_mm": float(part["mid"][1] + mine["y"])}
    if mine["lead"] < A.TURN_GAP_MM:
        return out | {"why": f"어느 쪽이 앞인지 뚜렷하지 않습니다(방향 구분 {mine['lead']:.1f} mm, 기준 {A.TURN_GAP_MM:.1f} mm)", "hidden": True}
    return out | {"deg": float(wrap(reg["dir"] + mine["deg"], reg["period"])), "why": ""}


def covered(points: np.ndarray, shapes: list[np.ndarray]) -> float:
    """큰 덩어리를 아는 부품들로 얼마나 채울 수 있는지(0~1). 부품끼리 붙은 것이면 1에 가깝고, 인형처럼 모르는 물건이면 낮다.
    points는 덩어리의 점들(x, y, 높이). 아는 모양을 돌려 가며 가장 잘 맞는 자리에 하나씩 대고, 높이가 맞는 칸을 지워 나간다."""
    cell, low = 2.0, points[:, :2].min(0) - 30
    size = np.ceil((np.ptp(points[:, :2], axis=0) + 60) / cell).astype(int) + 1
    ij = ((points[:, :2] - low) / cell).astype(int)
    tall = np.zeros((size[1], size[0]), np.float32)
    np.maximum.at(tall, (ij[:, 1], ij[:, 0]), points[:, 2].astype(np.float32))
    tall = cv2.morphologyEx(tall, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    step, refs = round(cell / A.CELL_MM), []
    for shape in shapes:
        for deg in range(0, 360, 15):
            ref = A.turned(shape, float(deg), 0.0, 0.0)[::step, ::step]
            i, j = np.nonzero(ref > A.LOW_MM)
            refs.append(ref[i.min():i.max() + 1, j.min():j.max() + 1])
    whole, near = (tall > A.LOW_MM).sum(), 3.0
    for _ in range(8):
        best = (0.0,)
        for ref in refs:
            if ref.shape[0] > tall.shape[0] or ref.shape[1] > tall.shape[1]:
                continue
            on, hit = ref > A.LOW_MM, 0.0
            for e in np.arange(A.LOW_MM, 70, 2.0):  # 높이 2 mm 층마다 겹치는 칸을 센다
                layer = ((ref >= e) & (ref < e + 2)).astype(np.float32)
                if layer.any():
                    hit = hit + cv2.matchTemplate(((tall >= e + 1 - near) & (tall < e + 1 + near)).astype(np.float32), layer, cv2.TM_CCORR)
            part = float(np.max(hit)) / on.sum()
            if part > best[0]:
                best = part, np.unravel_index(np.argmax(hit), hit.shape), ref
        if best[0] < 0.7:
            break
        _, (y, x), ref = best
        spot = tall[y:y + ref.shape[0], x:x + ref.shape[1]]
        spot[cv2.dilate(((ref > A.LOW_MM) & (np.abs(spot - ref) < near + 1)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    return 1 - float((tall > A.LOW_MM).sum() / max(whole, 1))


def alike(a: dict, b: dict) -> bool:
    """이름만 다른 같은 부품인가."""
    here = np.ones_like(a["shape"], bool)
    i, j = np.nonzero(a["shape"] > A.LOW_MM)
    seen = A.turned(a["shape"], 0.0, (A.HALF - j.mean()) * A.CELL_MM, (A.HALF - i.mean()) * A.CELL_MM)
    return compare((seen, here, here, 0.0, 0.0), b["shape"], 360.0)["cost"] < OTHER_COST


def register(part: dict, toward: float, period: float = 360.0) -> dict:
    """지금 놓인 모양을 기준으로 삼는다. toward는 앞이 향하는 각도(°)다. period는 돌려도 똑같이 생긴 각도다. 사진 한 장으로는 커넥터가 낮은 모터와 올덤의 홈을 믿을 만하게 나누지 못해 사람이 고른다."""
    seen = maps(part)[0]
    if part["top"] < A.LOW_MM + 4:
        raise ValueError("너무 낮은 부품이라 모양으로 알아볼 수 없습니다.")
    cells = part["low"] > max(A.LOW_MM, 0.5 * part["body"])
    return {"shape": seen, "dir": float(wrap(toward)), "period": float(period), "cut": A.LOW_MM, "gap": 0.0, "face_z": float(part["body"]), "area": float(cells.sum() * GRID**2), "cells": cells}


def model(reg: dict, deg: float, x: float, y: float) -> np.ndarray:
    """등록한 모양을 잰 자리와 각도로 옮긴 점들(x, y, 높이). 부품이 덜 찍혔을 때 잡을 자리를 찾는 데 쓴다."""
    i, j = np.nonzero(reg["shape"] > A.LOW_MM)
    px, py, a = (j - A.HALF) * A.CELL_MM, (i - A.HALF) * A.CELL_MM, math.radians(deg - reg["dir"])
    return np.c_[x + math.cos(a) * px - math.sin(a) * py, y + math.sin(a) * px + math.cos(a) * py, reg["shape"][i, j]]


def picture(reg: dict) -> np.ndarray:
    """사진이 없는 부품의 그림. 사진처럼 위가 X+, 왼쪽이 Y+이고 밝을수록 높다."""
    m = reg["shape"][25:176, 25:176].T[::-1, ::-1]  # 행 = X(위가 +), 열 = Y(왼쪽이 +)
    top = max(float(np.percentile(m[m > 0], 99)), 1.0)
    gray = np.where(m > 0, 70 + 170 * np.clip(m / top, 0, 1) ** 2, 40).astype(np.uint8)
    out = cv2.cvtColor(cv2.resize(gray, (300, 300), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    a = math.radians(reg["dir"])
    cv2.arrowedLine(out, (150, 150), (round(150 - 120 * math.sin(a)), round(150 - 120 * math.cos(a))), (0, 230, 255), 4, cv2.LINE_AA, tipLength=0.15)
    return out


def ready() -> dict[str, dict]:
    """미리 들어 있는 부품. 파일의 지도는 앞이 사진 오른쪽(-90°)을 본다."""
    out = {}
    for f in sorted(SHAPES.glob("*.npz")):
        with np.load(f) as d:
            shape = d["map"].astype(np.float32)
            out[str(d["name"])] = {"shape": shape, "dir": -90.0, "period": float(d["period"]), "preset": int(d["preset"]), "cut": A.LOW_MM, "gap": 0.0, "face_z": float(np.median(shape[shape > A.LOW_MM])), "area": float((shape > A.LOW_MM).sum() * A.CELL_MM**2), "built_in": True}
    return out
