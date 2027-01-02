"""시연 앱 「여러 부품 각도」 — 깊이 사진 한 장에서 부품을 모두 찾아, 등록한 특이점이 베이스 X축에서 몇 도에 있는지 잰다.

- 등록: 사진 속 부품의 한 면(단자대 윗면, 홈 바닥, 커넥터 윗면)을 고르면 자를 높이, 읽을 원, 0° 방향, 구분 범위를 정한다(register)
- 재기: 같은 원 위의 높이를 등록한 것과 비교한다(measure). 일치 점수가 낮거나 비슷한 방향이 둘이면 각도를 내지 않고 이유를 낸다
- 화면에서 「기울어진 면」을 켜고 고른 면은 높이 대신 그 면의 수직 벡터(법선)를 작업대에 눕힌 방향으로 잰다(register_slope, measure_slope)
- 화면에서 「선으로 재기」를 켜고 고르면 부품 테두리의 곧은 선으로 잰다(edge_line.py). 박스, 육각기둥처럼 윗면에 특이점이 없는 부품용이다
- 가려서 깊이가 없는 곳은 높이 0이 아니라 모르는 곳이다. 점수를 낼 때 두 사진에서 모두 보인 자리만 쓴다
- 높이는 사진에서 찾은 작업대 평면부터 잰다. 각도는 위에서 볼 때 베이스 X+가 0°, 반시계가 +다
- 높이 지도는 compare_angle.py의 함수로 만든다
앱(rotation_check_app.py)이 부른다. 단독 실행: python tray_angle.py (뒤에 디스크, 고정자, 스텝모터, 경사블록, 물결블록, S자블록, 박스, 육각기둥을 붙이면 그것만)   가상 사진으로 자체 점검한다. 로봇과 카메라를 쓰지 않는다
"""

import base64
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

import shape_fit
from edge_line import measure_edge, register_edge
from compare_angle import GRID, HALF, LOW_MM, MATCH_MIN, NEAR_CAMERA_MM, RISE_MM, SAME_SHAPE, STEPS, peak, read_rings, shape, table_frame, to_grid, wrap

AXIS_DEG, AXIS_SAME = 8.0, 0.9  # 특이점의 좌우 대칭축을 찾는 범위(°)와 닮아야 하는 정도
SHOW_DEG = 90.0  # 화면에 보일 때 더하는 각도(shown)

MIN_PX = 1500  # 이보다 작은 덩어리는 부스러기로 본다
TALL_MM = 200.0  # 작업대에서 이보다 높은 것은 사진에 찍힌 그리퍼다(실측 약 320 mm)
TILT_MAX_DEG = 5.0  # 찾은 평면이 베이스 바닥과 이보다 기울면 작업대가 아니거나 카메라 자리가 틀렸다
BLIND_PX = 61  # 깊이가 이보다 넓게 빈 곳은 사진 위아래 끝이나 그리퍼 자리다(부품 옆 그림자는 약 20픽셀). 12/28 실제 사진은 위 130줄과 아래 230줄이 비어 있었다
SEEN_MIN = 0.4  # 등록한 높이 차이 가운데 이 비율보다 적게 보이는 방향은 점수를 내지 않는다(가상 부품 시험으로 정했다)
SHIFT_MM = 1.6  # 중심을 무게중심에서 이만큼까지 옮겨 본다
HALF_SAME = 0.9  # 반 바퀴 돌린 모양과 이만큼 같으면 앞뒤를 구분할 수 없는 부품으로 본다
FACE_TOL_MM, FACE_SEEN, FACE_GAP = 2.5, 0.3, 0.3  # measure_outline: 특이점 면의 높이 차이(mm), 보여야 하는 비율, 다른 방향보다 더 보여야 하는 비율. 12/30 실제 사진에서 맞는 방향은 0.52 이상, 틀린 방향은 0 이하였다
FIT_NEAR, ROUND_MM, SIZE_TOL_MM = 0.15, 0.6, 1.5  # 함께 볼 테두리 점수 차이, 테두리 반지름의 흔들림이 이보다 작으면 둥근 부품, 윗면 반지름 차이
PARTIAL_MIN = 0.96  # 가장자리가 안 찍힌 곳에 걸친 부품은 윗면 테두리가 이만큼은 맞아야 각도를 믿는다. 25픽셀 가리면 0.93 아래이고 각도가 2.4°까지 틀렸다
RIVAL_GAP = 0.05  # 두 번째로 잘 맞는 방향과 점수 차이가 이보다 작으면 정하지 않는다

OTHER_SCORE = 0.6  # 일치 점수가 이보다 낮아야 등록한 부품이 아니라고 본다. 커넥터가 가려진 가상 스텝모터는 0.68 이상이었다
OTHER_TOP_MM = 4.0  # 맨 위 높이가 등록한 것과 이보다 다르면 등록한 부품이 아니다

SLOPE_DEG = (15.0, 70.0)  # 이만큼 기운 면만 법선으로 잰다. 덜 기울면 방향이 흔들리고, 더 기울면 위에서 거의 안 보인다
SLOPE_MM2 = 40.0  # 법선을 낼 면의 가장 작은 넓이
SLOPE_SAME_DEG = 8.0  # 기울기가 등록한 것과 이 안에서 같아야 같은 면이다
SLOPE_SEEN = 0.5  # 등록한 넓이의 이 비율은 보여야 한다


# ---------- 사진에서 부품 찾기 ----------

class NoPart(SystemExit):
    """사진에 부품이 없다. 부르는 쪽은 문장이 아니라 이 종류로 구분한다."""


def find_parts(depth: np.ndarray, k: dict, t: np.ndarray) -> dict:
    """사진 속 부품마다 높이 지도를 만든다. t는 카메라 → 베이스. 부품을 하나도 못 찾으면 SystemExit."""
    v, u = np.nonzero(np.isfinite(depth) & (depth >= NEAR_CAMERA_MM))
    if len(v) < 10000:
        raise SystemExit("깊이가 찍힌 점이 거의 없습니다.")
    z = depth[v, u].astype(float)
    p = np.stack([(u - k["cx"]) * z / k["fx"], (v - k["cy"]) * z / k["fy"], z], axis=1)
    r, origin = table_frame(p)
    tilt = math.degrees(math.acos(min(1.0, abs(t[2, :3] @ r[2]))))
    if tilt > TILT_MAX_DEG:
        raise SystemExit(f"사진에서 찾은 평면이 베이스 바닥과 {tilt:.1f}° 기울어 작업대로 볼 수 없습니다. 카메라 자리를 확인하세요.")
    x = t[0, :3] - (t[0, :3] @ r[2]) * r[2]  # 카메라에서 본 베이스 X축을 작업대 평면에 눕힌다
    x /= np.linalg.norm(x)
    base = t[:3, :3] @ origin + t[:3, 3]
    p = (p - origin) @ np.stack([x, np.cross(r[2], x), r[2]]).T + [base[0], base[1], 0.0]

    mask = np.zeros(depth.shape, np.uint8)
    high = p[:, 2] > RISE_MM  # 작업대에 깐 종이의 접힌 자국(약 5 mm)은 부품이 아니다
    mask[v[high], u[high]] = 1
    block = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, block), cv2.MORPH_OPEN, block)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    blind = np.ones(depth.shape, np.uint8)
    blind[v, u] = 0
    blind = cv2.dilate(cv2.morphologyEx(blind, cv2.MORPH_OPEN, np.ones((BLIND_PX, BLIND_PX), np.uint8)), np.ones((9, 9), np.uint8))
    cut_off = set(np.unique(labels[blind > 0]))
    at, (h, w), parts = labels[v, u], depth.shape, []
    big = [i for i in range(1, len(stats)) if stats[i, 4] >= MIN_PX]
    others = np.isin(at, big)  # 작은 덩어리는 몸통에 가려 끊겨 보이는 커넥터일 수 있어 가까운 부품의 지도에 남긴다
    for i in big:
        left, top, wide, tall, _ = stats[i]
        mine = p[(at == i) & high]
        if len(mine) < MIN_PX / 2 or np.percentile(mine[:, 2], 95) > TALL_MM:
            continue
        low, up = np.percentile(mine[:, :2], 0.2, axis=0), np.percentile(mine[:, :2], 99.8, axis=0)  # 튀는 점 몇 개가 크기를 정하지 않게 한다
        part = {"id": i, "mid": (low + up) / 2, "top": float(np.percentile(mine[:, 2], 99.5)), "why": ""}
        count, edges = np.histogram(mine[mine[:, 2] > 0.4 * part["top"], 2], bins=np.arange(0.4 * part["top"], part["top"] + 2, 1.0))
        part["body"] = min(float(edges[count.argmax()] + 0.5), part["top"])  # 가장 넓은 면. 단자대나 축이 솟아도 몸통을 기준으로 집는다
        if left <= 1 or top <= 1 or left + wide >= w - 1 or top + tall >= h - 1:
            part["why"] = "부품이 사진 끝에서 잘렸습니다"
        elif i in cut_off:
            part["why"] = "깊이가 찍히지 않는 곳(사진 위아래 끝, 그리퍼 앞)에 걸쳤습니다"
        elif (up - low).max() > 2 * HALF * GRID - 4:
            part["why"] = "부품끼리 붙어 있거나 너무 커서 나누지 못했습니다"
        part["partial"] = not part["why"].startswith("부품") and bool(part["why"])  # 그리퍼 그림자에 끝만 가렸다. 모양 전체로 보는 방식은 보이는 곳만으로 잰다
        if not part["why"] or part["partial"]:
            near = ((at == i) | ~others) & (np.abs(p[:, :2] - part["mid"]) < HALF * GRID).all(1)
            part["low"] = to_grid(p[near], part["mid"])
            cell = np.rint((p[near, :2] - part["mid"]) / GRID).astype(int) + HALF
            seen = np.zeros(part["low"].shape, np.uint8)
            seen[cell[:, 1], cell[:, 0]] = 1
            part["seen"] = cv2.erode(cv2.morphologyEx(seen, cv2.MORPH_CLOSE, block), np.ones((3, 3), np.uint8)).astype(np.float32)
        parts.append(part)
    if not parts:
        raise NoPart("부품을 찾지 못했습니다. 부품이 사진 안에 있는지, 그리퍼에 가려지지 않았는지 보세요.")
    # 번호는 화면에 보이는 순서(윗줄 왼쪽부터)로 매긴다
    rows: list[list[dict]] = []
    for part in sorted(parts, key=lambda q: stats[q["id"], 1] + stats[q["id"], 3] / 2):
        y = stats[part["id"], 1] + stats[part["id"], 3] / 2
        if rows and y - rows[-1][0]["_y"] < 90:
            rows[-1].append(part)
        else:
            rows.append([part])
        part["_y"] = y
    parts = [q for row in rows for q in sorted(row, key=lambda q: stats[q["id"], 0])]
    return {"parts": parts, "labels": labels, "u": u, "v": v, "p": p, "table_z": float(base[2]), "tall_mm": float(np.sort(p[p[:, 2] < TALL_MM, 2])[-200]), "k": k, "t": t}


def from_above(color: np.ndarray, k: dict, t: np.ndarray, table_z: float) -> tuple[np.ndarray, list[float]]:
    """사진을 작업대 위에서 똑바로 내려다본 모양으로 편다. (투명 배경 그림, [x 최소, x 최대, y 최소, y 최대]). 그림 위쪽이 X+, 왼쪽이 Y+이고 1 mm가 2픽셀이다."""
    h, w = color.shape[:2]
    corner = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    ray = np.c_[(corner[:, 0] - k["cx"]) / k["fx"], (corner[:, 1] - k["cy"]) / k["fy"], np.ones(4)] @ t[:3, :3].T
    xy = t[:2, 3] + ray[:, :2] * ((table_z - t[2, 3]) / ray[:, 2])[:, None]
    (x0, y0), (x1, y1) = xy.min(0), xy.max(0)
    to = np.float32(np.c_[y1 - xy[:, 1], x1 - xy[:, 0]] * 2)
    rgba = cv2.cvtColor(color if color.ndim == 3 else cv2.cvtColor(color, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2BGRA)
    return cv2.warpPerspective(rgba, cv2.getPerspectiveTransform(corner, to), (int((y1 - y0) * 2), int((x1 - x0) * 2))), [float(q) for q in (x0, x1, y0, y1)]


def cell_of(part: dict, xy) -> tuple[int, int]:
    x, y = np.rint((np.asarray(xy) - part["mid"]) / GRID).astype(int) + HALF
    return int(x), int(y)


def pick(scene: dict, u: float, v: float, far_px: float = 8) -> tuple[dict, tuple[int, int]]:
    """사진에서 누른 픽셀 → (부품, 높이 지도 칸). 부품에서 far_px 픽셀보다 멀면 ValueError."""
    d = np.hypot(scene["u"] - u, scene["v"] - v)
    d[scene["labels"][scene["v"], scene["u"]] == 0] = np.inf
    i = int(d.argmin())
    part = next((q for q in scene["parts"] if q["id"] == scene["labels"][scene["v"][i], scene["u"][i]]), None)
    if d[i] > far_px or part is None:
        raise ValueError("누른 자리에 부품이 없습니다. 부품 위를 누르세요.")
    if part["why"]:
        raise ValueError(f"이 부품은 쓸 수 없습니다. {part['why']}.")
    return part, cell_of(part, scene["p"][i, :2])


# ---------- 원둘레 높이와 일치 점수 ----------

def top_outline(part: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """몸통 윗면을 감싸는 볼록한 테두리의 (중심, 0.5°마다 중심에서 테두리까지 mm). 옆으로 나온 낮은 것과 그림자는 넣지 않아, 비스듬히 찍혀도 밀리지 않는다."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((part["low"] > 0.7 * part["body"]).astype(np.uint8))
    near = labels[HALF - 25 : HALF + 26, HALF - 25 : HALF + 26]  # 가운데 10 mm 안에 걸친 것이 이 부품이다
    sizes = [(stats[i, 4], i) for i in range(1, count) if (near == i).any()]
    if not sizes:
        return None
    ys, xs = np.nonzero(labels == max(sizes)[1])
    hull = cv2.convexHull(np.c_[xs, ys].astype(np.int32))[:, 0].astype(float)
    m = cv2.moments(hull.astype(np.float32))
    if m["m00"] < 200:
        return None
    c = np.array([m["m10"], m["m01"]]) / m["m00"]
    line = np.concatenate([np.linspace(a, b, 60, endpoint=False) for a, b in zip(hull, np.roll(hull, -1, 0))]) - c
    turn = np.degrees(np.arctan2(line[:, 1], line[:, 0])) % 360
    order = np.argsort(turn)
    return c, np.interp(np.arange(STEPS) * 360 / STEPS, turn[order], np.hypot(*line[order].T) * GRID, period=360)


def cut_body(part: dict, cut: float) -> dict | None:
    """cut보다 높은 곳만 남기고 무게중심을 구한다. 그림자로 끊긴 조각도 함께 쓴다. 남는 것이 없으면 None."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats((part["low"] > cut).astype(np.uint8))
    keep = [i for i in range(1, len(stats)) if stats[i, 4] >= 20]
    solid = np.isin(labels, keep)
    if solid.sum() < 200:
        return None
    ys, xs = np.nonzero(solid)
    return {"h": (part["low"] * solid).astype(np.float32), "solid": solid, "c": np.array([xs.mean(), ys.mean()])}


def read_part(part: dict, body: dict, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(원둘레 높이, 그 자리가 보였는지 0/1). 행이 반지름, 열이 각도다."""
    return read_rings(body["h"], body["c"], radii), (read_rings(part["seen"], body["c"], radii) > 0.99).astype(np.float32)


def match(ref: tuple[np.ndarray, np.ndarray], new: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """기준을 0.5°씩 돌리며 낸 일치 점수(1이면 같다). 원마다 평균을 빼고, 두 사진에서 모두 보인 자리만 쓴다."""
    (a, wa), (b, wb) = ref, new
    slide = lambda x, y: np.fft.irfft(np.conj(np.fft.rfft(x)) * np.fft.rfft(y), STEPS)
    n = np.maximum(slide(wa, wb), 1.0)
    sa, sb = slide(wa * a, wb), slide(wa, wb * b)
    both = (slide(wa * a, wb * b) - sa * sb / n).sum(0)
    va, vb = (slide(wa * a * a, wb) - sa * sa / n).sum(0), (slide(wa, wb * b * b) - sb * sb / n).sum(0)
    whole = lambda x, w: float(((w * x * x).sum(1) - (w * x).sum(1) ** 2 / np.maximum(w.sum(1), 1)).sum())
    ok = (va > SEEN_MIN * whole(a, wa)) & (vb > SEEN_MIN * whole(b, wb))
    return np.where(ok, both / np.sqrt(np.maximum(va * vb, 1e-6)), 0.0)


def settle(ref: tuple[np.ndarray, np.ndarray], part: dict, body: dict, radii: np.ndarray, value) -> tuple[np.ndarray, np.ndarray]:
    """중심을 조금씩 옮겨 가며 value(점수)가 가장 높은 (점수, 중심)을 찾는다. 테두리가 가려지면 무게중심이 0.5 mm쯤 밀리기 때문이다."""
    at = lambda c: match(ref, read_part(part, {**body, "c": c}, radii))
    best, c = at(body["c"]), body["c"]
    for step in (2, 1, 0.5):
        while True:
            near = [c + np.array(q) * step for q in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            near = [(at(q), q) for q in near if np.abs(q - body["c"]).max() * GRID <= SHIFT_MM]
            top = max(near, key=lambda q: value(q[0]), default=None)
            if top is None or value(top[0]) <= value(best):
                break
            best, c = top
    return best, c


# ---------- 특이점 등록 ----------

def face_cells(hmap: np.ndarray, sx: int, sy: int) -> np.ndarray:
    """누른 칸에서 이어지고 한 평면에 있는 칸들(True). 평면은 모은 칸으로 다시 맞추며 3번 되풀이한다."""
    around = hmap[max(0, sy - 1) : sy + 2, max(0, sx - 1) : sx + 2]
    start = float(np.median(around)) if around.size else 0.0
    if start <= LOW_MM:
        raise ValueError("누른 자리에 부품이 없습니다. 작업대 말고 부품 위를 누르세요.")
    ys, xs = np.mgrid[: hmap.shape[0], : hmap.shape[1]]
    plane, cells = np.array([0.0, 0.0, start]), np.zeros(hmap.shape, bool)
    for _ in range(3):
        off = np.abs(hmap - (plane[0] * (xs - sx) + plane[1] * (ys - sy) + plane[2])) >= 0.8
        off[sy, sx] = False
        wall = np.pad(off.astype(np.uint8), 1)
        cv2.floodFill(hmap.astype(np.float32).copy(), wall, (sx, sy), 0, 0.6, 0.6, 4 | cv2.FLOODFILL_MASK_ONLY | (2 << 8))
        cells = wall[1:-1, 1:-1] == 2
        if cells.sum() < 30:
            raise ValueError("면이 너무 작습니다. 더 넓은 면을 누르세요.")
        a = np.stack([xs[cells] - sx, ys[cells] - sy, np.ones(cells.sum())], axis=1)
        plane = np.linalg.lstsq(a, hmap[cells], rcond=None)[0]
    return cells


def tops(s: np.ndarray) -> list[tuple[float, float]]:
    """일치 점수의 봉우리 [(각도, 점수)]를 높은 순서로. 서로 15° 넘게 떨어진 것만."""
    out: list[tuple[float, float]] = []
    for i in sorted(np.nonzero((s >= np.roll(s, 1)) & (s > np.roll(s, -1)))[0], key=lambda i: -s[i]):
        deg = peak(s, int(i)) * 360 / STEPS
        if all(abs(wrap(deg - d)) > 15 for d, _ in out):
            out.append((float(deg), float(s[i])))
    return out


def mirror_axis(ref: tuple[np.ndarray, np.ndarray], start: float) -> float:
    """start(°) 둘레 AXIS_DEG 안에서 원둘레 높이가 좌우로 가장 닮은 축(°). 안 찍힌 쪽이 있어도 치우치지 않는다. 좌우가 닮지 않은 모양이면 start 그대로다."""
    rings, seen = ref
    twice, index, scores = round(2 * start / 360 * STEPS), np.arange(STEPS), []
    turns = np.arange(-round(2 * AXIS_DEG / 360 * STEPS), round(2 * AXIS_DEG / 360 * STEPS) + 1)
    for n in turns:
        flip = (twice + n - index) % STEPS
        both = seen * seen[:, flip]
        a, b, total = rings, rings[:, flip], max(float(both.sum()), 1.0)
        a, b = a - (a * both).sum() / total, b - (b * both).sum() / total
        scores.append(float((a * b * both).sum() / max(math.sqrt(float((a * a * both).sum() * (b * b * both).sum())), 1e-6)))
    i = int(np.argmax(scores))
    if scores[i] < AXIS_SAME or i in (0, len(turns) - 1):
        return start
    low, mid, high = scores[i - 1 : i + 2]
    bend = low - 2 * mid + high
    return (twice + turns[i] + (0.5 * (low - high) / bend if bend else 0.0)) / 2 * 360 / STEPS


# ---------- 기울어진 면의 법선 ----------

def slope_map(part: dict) -> tuple[np.ndarray, np.ndarray]:
    """칸마다 둘레 3.6 mm로 낸 (기울기 °, 법선을 작업대에 눕힌 방향 °)."""
    n = np.arange(-4, 5, dtype=np.float32)
    kernel = np.tile(n / (9 * (n**2).sum() * GRID), (9, 1))
    gx, gy = cv2.filter2D(part["low"], cv2.CV_32F, kernel), cv2.filter2D(part["low"], cv2.CV_32F, kernel.T)
    return np.degrees(np.arctan(np.hypot(gx, gy))), np.degrees(np.arctan2(-gy, -gx))


def slope_face(part: dict, seed: np.ndarray) -> dict | None:
    """seed 칸들에서 넓혀 간 한 평면. 평면을 다시 맞추며 4번 되풀이한다. 칸이 모자라면 None."""
    hmap, cells = part["low"], seed
    ys, xs = np.mgrid[: hmap.shape[0], : hmap.shape[1]]
    for _ in range(4):
        if cells.sum() < 30:
            return None
        a, b, c = np.linalg.lstsq(np.stack([xs[cells], ys[cells], np.ones(cells.sum())], axis=1), hmap[cells], rcond=None)[0]
        steep = math.hypot(a, b) / GRID
        on = (np.abs(hmap - (a * xs + b * ys + c)) < 0.2 + 0.6 * math.hypot(1, steep)) & (part["seen"] > 0) & (hmap > LOW_MM)
        on = cv2.morphologyEx(cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0  # 폭 3 mm가 안 되는 띠는 옆 면과 만나는 모서리라 뺀다
        labels = cv2.connectedComponents(on.astype(np.uint8), connectivity=4)[1]
        cells = labels == np.bincount(labels[cells & on]).argmax() if (cells & on).any() else on & False
    if cells.sum() < 30:
        return None
    low, high = np.percentile(hmap[cells], (2, 98))
    return {"deg": math.degrees(math.atan2(-b, -a)), "tilt": math.degrees(math.atan(steep)), "area": float(cells.sum() * GRID**2), "low": float(low), "high": float(high), "cells": cells}


def slope_faces(part: dict, tilt: float, low: float, high: float) -> list[dict]:
    """기울기와 높이가 비슷한 면들을 넓은 순서로. 같은 방향(±20°)에서는 가장 넓은 것 하나만 낸다."""
    lean, toward = slope_map(part)
    left, out = (np.abs(lean - tilt) < SLOPE_SAME_DEG + 2) & (part["low"] > low - 2) & (part["low"] < high + 2) & (part["seen"] > 0), []
    while left.sum() * GRID**2 > SLOPE_MM2 / 4:
        count = np.histogram(toward[left], bins=72, range=(-180, 180))[0]
        at = -177.5 + 5 * int(np.sum([np.roll(count, n) for n in range(-2, 3)], axis=0).argmax())
        mine = left & (np.abs(wrap(toward - at)) < 20)
        left &= ~mine
        labels, stats = cv2.connectedComponentsWithStats(mine.astype(np.uint8))[1:3]
        face = slope_face(part, labels == 1 + int(stats[1:, 4].argmax()))
        if face and abs(face["tilt"] - tilt) < SLOPE_SAME_DEG and all(abs(wrap(face["deg"] - q["deg"])) > 10 for q in out):
            out.append(face)
    return sorted(out, key=lambda q: -q["area"])


def register_slope(part: dict, sx: int, sy: int) -> dict:
    """누른 기울어진 면을 특이점으로. 쓸 수 없는 면이면 ValueError."""
    seed = np.zeros(part["low"].shape, bool)
    seed[max(0, sy - 4) : sy + 5, max(0, sx - 4) : sx + 5] = True
    face = slope_face(part, seed & (part["seen"] > 0))
    if face is None or not face["cells"][sy, sx] or face["area"] < SLOPE_MM2:
        raise ValueError(f"평평한 면을 {SLOPE_MM2:.0f} mm² 넘게 찾지 못했습니다. 기울어진 면의 가운데를 누르세요.")
    if not SLOPE_DEG[0] <= face["tilt"] <= SLOPE_DEG[1]:
        raise ValueError(f"누른 면의 기울기가 {face['tilt']:.0f}°입니다. {SLOPE_DEG[0]:.0f}~{SLOPE_DEG[1]:.0f}° 기운 면만 됩니다. 수평한 면이면 「기울어진 면」 체크를 끄고 누르세요.")
    lean, toward = slope_map(part)
    same = (np.abs(lean - face["tilt"]) < SLOPE_SAME_DEG) & (part["low"] > face["low"]) & (part["low"] < face["high"]) & (part["seen"] > 0)
    off = np.abs(wrap(toward - face["deg"]))
    if (same & (off > 15) & (off < 45)).sum() > 0.5 * (same & (off <= 15)).sum():
        raise ValueError("둥글게 휜 면이라 법선 방향이 하나로 정해지지 않습니다. 평평하게 기운 면을 누르세요.")
    turns = [wrap(q["deg"] - face["deg"]) % 360 for q in slope_faces(part, face["tilt"], face["low"], face["high"]) if q["area"] > 0.6 * face["area"] and abs(wrap(q["deg"] - face["deg"])) > 10]
    period = 360 / (len(turns) + 1)
    if any(abs(wrap(turn, period)) > 8 for turn in turns):
        raise ValueError("비슷하게 기운 면이 여러 개라 어느 면인지 구분할 수 없습니다. 하나뿐인 면을 누르세요.")
    cut = max(LOW_MM, 0.6 * face["low"])
    if cut_body(part, cut) is None:
        raise ValueError("이 면으로는 부품 모양을 나눌 수 없습니다. 다른 면을 누르세요.")
    return {"cut": cut, "gap": face["high"] - face["low"], "dir": face["deg"], "period": period, "face_z": (face["low"] + face["high"]) / 2} | {n: face[n] for n in ("tilt", "low", "high", "area", "cells")}


def measure_slope(reg: dict, part: dict, out: dict) -> dict:
    """등록한 면과 기울기, 높이가 같은 면을 찾아 법선 방향을 낸다. 점수는 등록한 넓이 가운데 보인 비율이다."""
    faces = slope_faces(part, reg["tilt"], reg["low"], reg["high"])
    if not faces:
        return out | {"why": f"{reg['tilt']:.0f}° 기운 면이 보이지 않습니다. 카메라 반대쪽을 보고 있거나 다른 부품입니다", "differs": True}
    best = faces[0]
    out |= {"score": min(1.0, best["area"] / reg["area"])}
    if out["score"] < SLOPE_SEEN:
        return out | {"why": f"기울어진 면이 {out['score'] * 100:.0f}%만 보입니다(기준 {SLOPE_SEEN * 100:.0f}%)"}
    if best["area"] > 1.5 * reg["area"]:
        return out | {"why": "기울어진 면이 등록한 것보다 훨씬 넓습니다. 다른 부품입니다", "differs": True}
    if any(q["area"] > 0.6 * best["area"] and abs(wrap(q["deg"] - best["deg"], reg["period"])) > 10 for q in faces[1:]):
        return out | {"why": "비슷하게 기운 면이 둘이라 정할 수 없습니다"}
    return out | {"deg": float(wrap(best["deg"], reg["period"]))}


def register(part: dict, sx: int, sy: int, center: np.ndarray | None = None) -> dict:
    """누른 면에서 자를 높이, 읽을 반지름, 0° 방향, 구분 범위를 정한다. 쓸 수 없는 면이면 ValueError."""
    cells = face_cells(part["low"], sx, sy)
    cut = max(LOW_MM, float(np.median(part["low"][cells])) * 0.6)
    body = cut_body(part, cut)
    if body is None or not body["solid"][sy, sx]:
        raise ValueError("이 면으로는 부품 모양을 나눌 수 없습니다. 다른 면을 누르세요.")
    if center is not None:
        body["c"] = center
    cx, cy = body["c"]
    ys, xs = np.nonzero(cells)
    away = np.hypot(xs - cx, ys - cy) * GRID
    if away.max() < 6:
        raise ValueError("중심에 있는 면은 돌아도 그대로라 쓸 수 없습니다. 중심에서 떨어진 면을 누르세요.")
    every = np.arange(2, 50, 0.5)
    high = read_rings(body["h"], body["c"], every)
    on = (high > cut).mean(1)
    # 면의 가장자리 1.5 mm까지 읽어야 어디서 끝나는지 안다. 둥근 테두리는 깊이가 튀어서 뺀다
    keep = [i for i in range(2, len(every) - 2) if max(3, away.min() - 1.5) <= every[i] <= min(45, away.max() + 1.5) and abs(on[i - 2] - on[i + 2]) < 0.5]
    if len(keep) < 4:
        raise ValueError("읽을 원이 너무 적습니다. 더 넓은 면을 누르세요.")
    ring = np.rint((away - every[0]) / 0.5).astype(int)
    use = np.isin(ring, keep)
    diff = np.abs(body["h"][ys[use], xs[use]] - np.median(high, axis=1)[ring[use]])
    gap = float(np.percentile(diff, 90)) if len(diff) else 0.0
    if gap < 1:
        raise ValueError(f"주변과 높이 차이가 {gap:.1f} mm뿐입니다. 1 mm 넘게 차이 나는 면을 누르세요.")
    # 홈처럼 양쪽으로 이어진 면은 누른 쪽만 본다
    turn, toward = np.arctan2(ys[use] - cy, xs[use] - cx), math.atan2(sy - cy, sx - cx)
    for _ in range(6):
        side = (diff > 1) & (np.cos(turn - toward) > 0.7)
        if side.any():
            toward = math.atan2((diff * np.sin(turn))[side].sum(), (diff * np.cos(turn))[side].sum())
    ref = read_part(part, body, every[keep])
    if center is None:  # 반 바퀴 돌려도 같은 부품이면 두 모양이 꼭 겹치는 곳이 중심이다
        half = lambda s: float(s[STEPS // 2 - 30 : STEPS // 2 + 31].max())
        scores, moved = settle(ref, part, body, every[keep], half)
        rise = (ref[0] - ref[0].mean(1, keepdims=True)) ** 2 * ref[1]
        if half(scores) >= HALF_SAME and (rise * np.roll(ref[1], STEPS // 2, 1)).sum() > 0.8 * rise.sum():  # 맞은편이 가려져 못 본 것은 같다고 하지 않는다
            return register(part, sx, sy, (body["c"] + moved) / 2)
    twins = [abs(wrap(d)) for d, s in tops(match(ref, ref))[1:] if s >= (SAME_SHAPE if center is None else HALF_SAME)]
    outline = top_outline(part)
    if not twins and center is None and outline is not None and outline[1].std() > ROUND_MM:
        ref = read_part(part, {**body, "c": outline[0]}, every[keep])
        # 거울 대칭으로 다듬은 방향이 아니라 누른 면의 방향을 쓴다. 테두리와 함께 저장하므로 언제나 같은 기준이다
        return {"cut": cut, "radii": every[keep], "rings": ref[0], "seen": ref[1], "gap": gap, "dir": wrap(math.degrees(toward)), "period": 360.0, "hull": outline[1],
                "face_z": float(np.median(part["low"][cells])), "area": float(cells.sum() * GRID**2), "cells": cells}
    return {
        "cut": cut, "radii": every[keep], "rings": ref[0], "seen": ref[1], "gap": gap, "dir": wrap(mirror_axis(ref, math.degrees(toward))), "period": 360 / round(360 / min(twins)) if twins else 360.0,
        "face_z": float(np.median(part["low"][cells])), "area": float(cells.sum() * GRID**2), "cells": cells,
    }


FEATURE, SLOPE = ("cut", "gap", "dir", "period", "face_z", "area"), ("tilt", "low", "high")  # 등록 파일에 적는 값. SLOPE는 기울어진 면만


def save_feature(path: Path, reg: dict) -> None:
    keep = {n: float(reg[n]) for n in FEATURE + (SLOPE if "tilt" in reg else ("edge",) if "edge" in reg else ()) + (("top",) if "top" in reg else ())}
    if "goal" in reg:
        keep["goal"] = float(reg["goal"])
    if "hull" in reg:
        keep["hull"] = np.round(reg["hull"], 3).tolist()
    if "edge" in reg:
        keep["wide"] = np.round(reg["wide"], 3).tolist()
    path.parent.mkdir(exist_ok=True)
    if "preset" in reg:
        keep["preset"] = int(reg["preset"])
    if "shape" in reg:  # 높이 지도는 0.01 mm 단위 그림으로 적는다
        image = cv2.imencode(".png", np.rint(reg["shape"] * 100).clip(0, 65535).astype(np.uint16))[1]
        path.write_text(json.dumps({**keep, "photo": reg.get("photo", ""), "shape": base64.b64encode(image.tobytes()).decode()}, ensure_ascii=False), encoding="utf-8")
        return
    path.write_text(json.dumps({**keep, "photo": reg.get("photo", "")} if "tilt" in reg or "edge" in reg else {**keep, "photo": reg.get("photo", ""), "radii": reg["radii"].tolist(), "rings": np.round(reg["rings"], 2).tolist(), "seen": reg["seen"].astype(int).tolist()}, ensure_ascii=False), encoding="utf-8")


def square_dir(hull: np.ndarray, toward: float) -> float:
    """네모난 몸통이면 앞 방향을 가장 가까운 옆면에 수직이 되게 맞춘다. 커넥터는 작아서 누른 면만 보고 정한 방향이 1° 넘게 틀리기도 한다(12/31 모터 1.2°)."""
    turn, h = np.arange(STEPS) * 2 * math.pi / STEPS, hull - hull.mean()
    wave = (h * np.exp(-4j * turn)).sum() * 2 / STEPS  # 네 모서리가 만드는 물결의 크기와 자리
    off = (math.degrees(-np.angle(wave) / 4) + 45 - toward + 45) % 90 - 45
    return wrap(toward + off) if abs(wave) > 1.0 and abs(off) < 5 else toward


def outline_points(reg: dict, deg: float, x: float, y: float, high: float) -> np.ndarray:
    """등록한 윗면을 잰 자리와 각도로 옮긴 점들(x, y, 높이). 0.4 mm 간격이다."""
    gx, gy = (q.ravel() for q in np.meshgrid(*[np.arange(-40, 40.1, 0.4)] * 2))
    turn = (np.degrees(np.arctan2(gy, gx)) - (deg - reg["dir"])) % 360
    on = np.hypot(gx, gy) <= np.interp(turn, np.arange(STEPS) * 360 / STEPS, reg["hull"], period=360)
    return np.c_[x + gx[on], y + gy[on], np.full(on.sum(), high)]


def load_feature(path: Path) -> dict:
    try:
        reg = json.loads(path.read_text(encoding="utf-8"))
        if not all(math.isfinite(reg[n]) for n in ("top", "goal") if n in reg):
            raise ValueError
        if "shape" in reg:
            image = cv2.imdecode(np.frombuffer(base64.b64decode(reg["shape"]), np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None or image.shape != (2 * shape_fit.A.HALF,) * 2 or not all(math.isfinite(reg[n]) for n in FEATURE):
                raise ValueError
            return reg | {"shape": image.astype(np.float32) / 100}
        if "tilt" in reg:
            if not reg["photo"] or not all(math.isfinite(reg[n]) for n in FEATURE + SLOPE):
                raise ValueError
            return reg
        if "edge" in reg:
            reg["wide"] = np.array(reg["wide"], float)
            if not reg["photo"] or reg["wide"].shape != (STEPS,) or not np.isfinite(reg["wide"]).all() or not all(math.isfinite(reg[n]) for n in FEATURE + ("edge",)):
                raise ValueError
            return reg
        reg["radii"], reg["rings"] = np.array(reg["radii"], float), np.array(reg["rings"], np.float32)
        reg["seen"] = np.array(reg["seen"], np.float32)
        if "hull" in reg:
            reg["hull"] = np.array(reg["hull"], float)
            if reg["hull"].shape != (STEPS,) or not np.isfinite(reg["hull"]).all():
                raise ValueError
            reg["dir"] = square_dir(reg["hull"], reg["dir"])
        if reg["rings"].shape != (len(reg["radii"]), STEPS) or reg["seen"].shape != reg["rings"].shape or not all(math.isfinite(reg[n]) for n in FEATURE):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        raise SystemExit(f"등록 파일 {path.name}을 읽지 못했습니다. 특이점을 다시 등록하세요.") from None
    return reg


# ---------- 재기 ----------

def measure_outline(reg: dict, part: dict, body: dict, out: dict) -> dict:
    """윗면이 둥글지 않은 부품(네모난 모터). 특이점이 보이는 자리로 대략의 방향을, 윗면 테두리로 정확한 각도를 정한다.
    몸통이 네모면 원둘레 일치 점수는 90° 틀린 방향도 0.93까지 나와 쓸 수 없다(12/30 실제 사진)."""
    found = top_outline(part)
    if found is None:
        return out | {"why": "부품 윗면을 찾지 못했습니다"}
    c, wide = found
    out |= {"x_mm": float(part["mid"][0] + (c[0] - HALF) * GRID), "y_mm": float(part["mid"][1] + (c[1] - HALF) * GRID)}
    if abs(wide.mean() - reg["hull"].mean()) > SIZE_TOL_MM:
        return out | {"score": 0.0, "why": "윗면 크기가 등록한 부품과 다릅니다", "differs": True}
    a, b = reg["hull"] - reg["hull"].mean(), wide - wide.mean()
    fit = np.fft.irfft(np.conj(np.fft.rfft(a)) * np.fft.rfft(b), STEPS) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-6)
    out |= {"score": float(fit.max())}
    if fit.max() < MATCH_MIN:
        return out | {"why": f"윗면 모양이 {math.floor(fit.max() * 100)}%만 맞습니다(기준 {MATCH_MIN * 100:.0f}%)", "differs": fit.max() < OTHER_SCORE}
    heights, seen = read_part(part, {**body, "c": c}, reg["radii"])
    turn = np.arange(STEPS) * 360 / STEPS
    level = lambda h, s: (s > 0) & (np.abs(h - reg["face_z"]) < FACE_TOL_MM)
    # 카메라 쪽에 따라 특이점의 안쪽이나 바깥쪽만 보이므로 반지름은 따지지 않고, 각도마다 그 높이의 면이 1.5 mm 넘게 이어지는지만 본다
    face = ((level(reg["rings"], reg["seen"]).sum(0) >= 3) & (np.abs(wrap(turn - reg["dir"])) < 60)).astype(float)
    same = level(heights, seen).sum(0) >= 3
    vote = np.where(same, 1.0, np.where((seen > 0).mean(0) > 0.7, -1.0, 0.0))  # 잘 보이는데 그 높이가 없으면 뺀다. 가려진 곳은 세지 않는다
    # 테두리가 맞는 방향마다 특이점이 얼마나 보이는지
    ways = [(float((np.roll(face, round(d * STEPS / 360)) * vote).sum() / max(face.sum(), 1)), d) for d, s in tops(fit) if s > fit.max() - FIT_NEAR]
    ways.sort(reverse=True)
    if ways[0][0] < FACE_SEEN or (len(ways) > 1 and ways[0][0] - ways[1][0] < FACE_GAP):
        return out | {"why": f"특이점이 {max(ways[0][0], 0) * 100:.0f}%만 보여 방향을 정할 수 없습니다"}
    return out | {"deg": float(wrap(reg["dir"] + ways[0][1], 360))}


def measure(reg: dict, part: dict) -> dict:
    """특이점이 베이스 X축에서 몇 도에 있는지. 못 재면 deg가 None이고 why에 이유가 있다. 모양이 등록한 부품과 확실히 다르면 differs도 True다."""
    out = {"x_mm": float(part["mid"][0]), "y_mm": float(part["mid"][1]), "deg": None, "score": None, "why": part["why"]}
    if "shape" in reg:
        return out if part["why"] and not part.get("partial") else shape_fit.measure(reg, part, out | {"why": ""})
    if "edge" in reg:
        return out if part["why"] else measure_edge(reg, part, out)
    if part.get("partial") and "hull" in reg:  # 가장자리만 가렸으면 재 본다. 윗면 크기와 테두리, 특이점을 모두 따로 확인하므로 정말 가렸으면 거기서 걸린다(12/31 모터)
        part, out = part | {"why": ""}, out | {"why": ""}
    body = None if part["why"] else cut_body(part, reg["cut"])
    if body is None:
        return out | {"why": out["why"] or "등록한 부품보다 낮습니다", "differs": not out["why"]}
    out |= {"x_mm": float(part["mid"][0] + (body["c"][0] - HALF) * GRID), "y_mm": float(part["mid"][1] + (body["c"][1] - HALF) * GRID)}
    if "tilt" in reg:
        return measure_slope(reg, part, out)
    if "hull" in reg:
        got = measure_outline(reg, part, body, out)
        if part.get("partial") and got["deg"] is not None and got["score"] < PARTIAL_MIN:
            return got | {"deg": None, "why": f"가장자리가 가려 윗면 모양이 {math.floor(got['score'] * 100)}%만 맞습니다(가린 부품의 기준 {PARTIAL_MIN * 100:.0f}%)"}
        return got
    ref = (reg["rings"], reg["seen"])
    if reg["period"] == 180:  # 등록할 때처럼 중심을 맞춘다. 다른 부품에 쓰면 네모난 몸통이 90° 틀린 방향에도 맞는다(가상 스텝모터에서 확인)
        scores, _ = settle(ref, part, body, reg["radii"], lambda s: float(s.max()))
    else:
        scores = match(ref, read_part(part, body, reg["radii"]))
    found = [q for q in tops(scores) if q[1] > 0]
    if not found:
        return out | {"why": "특이점이 있을 자리가 가려졌습니다"}
    (deg, score), rivals = found[0], [s for d, s in found[1:] if abs(wrap(d - found[0][0], reg["period"])) > 10]
    out |= {"score": score}
    if score < MATCH_MIN:
        return out | {"why": f"일치 점수가 {math.floor(score * 100) / 100:.2f}로 낮습니다(기준 {MATCH_MIN:.2f}). 특이점이 가려졌거나 다른 부품입니다", "differs": score < OTHER_SCORE}
    if rivals and score - rivals[0] < RIVAL_GAP:
        return out | {"why": "비슷하게 맞는 방향이 둘이라 정할 수 없습니다"}
    return out | {"deg": float(wrap(reg["dir"] + deg, reg["period"]))}


def is_other(reg: dict, part: dict, result: dict) -> bool:
    """못 잰 것이 등록한 부품이 아닌지. 가려져서 못 잰 것일 수 있으면 False다. 높이를 함께 저장하기 전에 등록한 것은 모양만 본다."""
    if result["deg"] is not None or part["why"] and not part.get("partial"):
        return False
    if "shape" in reg:
        return bool(result.get("differs")) and not part.get("partial")
    if part.get("partial"):
        return False
    return bool(result.get("differs")) or ("top" in reg and abs(part["top"] - reg["top"]) > OTHER_TOP_MM)


def to_pixel(scene: dict, x: float, y: float, h: float) -> tuple[int, int]:
    k, t = scene["k"], scene["t"]
    c = (np.array([x, y, scene["table_z"] + h]) - t[:3, 3]) @ t[:3, :3]
    return round(c[0] / c[2] * k["fx"] + k["cx"]), round(c[1] / c[2] * k["fy"] + k["cy"])


def shown(deg: float) -> float:
    """화면과 기록에 쓰는 각도. 붙여 둔 각도기 용지처럼 사진 오른쪽이 0°다(12/29 사진에서 용지 0°가 로봇 X+에서 -90°). 계산은 모두 X+가 0°인 값으로 한다."""
    return wrap(deg + SHOW_DEG)


def write_deg(image: np.ndarray, deg: float, at: tuple[int, int], size: float) -> None:
    """각도(X+가 0°)를 각도기 눈금으로 바꿔 at(글자 가운데)에 쓴다. OpenCV 글꼴에 ° 기호가 없어 작은 원을 그린다. 사진 밖으로 나가지 않게 당긴다."""
    text, thick = f"{shown(deg):.1f}", max(1, round(2.5 * size))
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thick)
    r = max(2, round(5 * size))
    x = int(np.clip(at[0] - w // 2, 6, max(6, image.shape[1] - w - 4 * r - 6)))
    y = int(np.clip(at[1] + h // 2, h + 6, max(h + 6, image.shape[0] - 8)))
    for ink, wide in ((0, 0, 0), thick + max(3, round(5 * size))), ((0, 230, 255), thick):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, ink, wide, cv2.LINE_AA)
        cv2.circle(image, (x + w + r + 2, y - h + r), r, ink, max(1, wide - thick // 2), cv2.LINE_AA)


def draw(color: np.ndarray, scene: dict, results: list[dict], picked: tuple[dict, dict] | None = None) -> np.ndarray:
    """번호와 잰 방향(노란 화살표)을 사진에 그린다. 못 잰 부품은 빨간 번호다. picked는 (부품, 등록)이고 고른 면을 노랗게 칠한다."""
    out = color.copy()
    if picked:
        part, reg = picked
        mine = scene["labels"][scene["v"], scene["u"]] == part["id"]
        cell = np.rint((scene["p"][mine, :2] - part["mid"]) / GRID).astype(int) + HALF
        ok = ((cell >= 0) & (cell <= 2 * HALF)).all(1)
        ok[ok] = reg["cells"][cell[ok, 1], cell[ok, 0]]
        v, u = scene["v"][mine][ok], scene["u"][mine][ok]
        out[v, u] = (out[v, u] * 0.4 + np.array([0, 230, 255]) * 0.6).astype(np.uint8)
    for n, (part, r) in enumerate(zip(scene["parts"], results), 1):
        at = to_pixel(scene, r["x_mm"], r["y_mm"], part["top"])
        if r["deg"] is not None:
            a = math.radians(r["deg"])
            tip = to_pixel(scene, r["x_mm"] + 40 * math.cos(a), r["y_mm"] + 40 * math.sin(a), part["top"])
            cv2.arrowedLine(out, at, tip, (0, 0, 0), 9, cv2.LINE_AA, tipLength=0.2)
            cv2.arrowedLine(out, at, tip, (0, 230, 255), 5, cv2.LINE_AA, tipLength=0.2)
            write_deg(out, r["deg"], (round(at[0] + 1.35 * (tip[0] - at[0])), round(at[1] + 1.35 * (tip[1] - at[1]))), 1.1)
        for ink, thick in (((0, 0, 0), 12), ((255, 255, 255) if r["deg"] is not None or not r["why"] else (70, 70, 255), 4)):
            cv2.putText(out, str(n), (at[0] - 14, at[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 1.5, ink, thick, cv2.LINE_AA)
    return out


def snapshot(color: np.ndarray, scene: dict, part: dict, reg: dict) -> np.ndarray:
    """등록한 부품만 잘라 낸 사진. 고른 면은 노랗고 화살표가 특이점 방향이다."""
    out, (x, y), a = draw(color, scene, [], (part, reg)), part["mid"], math.radians(reg["dir"])
    at, tip = to_pixel(scene, x, y, part["top"]), to_pixel(scene, x + 38 * math.cos(a), y + 38 * math.sin(a), part["top"])
    for ink, thick in ((0, 0, 0), 7), ((0, 230, 255), 3):
        cv2.arrowedLine(out, at, tip, ink, thick, cv2.LINE_AA, tipLength=0.2)
    r = round(1.25 * math.dist(at, tip))
    out = out[max(0, at[1] - r) : at[1] + r, max(0, at[0] - r) : at[0] + r].copy()
    write_deg(out, reg["dir"], (out.shape[1] // 2, 24 if tip[1] > at[1] else out.shape[0] - 24), 1.0)  # 화살표 반대쪽
    return out


def height_picture(reg: dict) -> np.ndarray:
    """사진 없이 저장한 예전 등록용. 저장된 원둘레 높이를 위에서 본 그림으로 편다(밝을수록 높다). 사진처럼 위가 X+, 왼쪽이 Y+다."""
    if "shape" in reg:
        return shape_fit.picture(reg)
    v, u = np.mgrid[-150:151, -150:151] / 3.0  # 1 mm = 3픽셀
    ring, step = np.rint((np.hypot(u, v) - reg["radii"][0]) / 0.5).astype(int), np.rint(np.arctan2(-u, -v) / (2 * math.pi) * STEPS).astype(int) % STEPS
    index = np.searchsorted(reg["radii"], reg["radii"][0] + ring * 0.5).clip(0, len(reg["radii"]) - 1)
    on = (ring >= 0) & (np.abs(reg["radii"][index] - reg["radii"][0] - ring * 0.5) < 0.1) & (reg["seen"][index, step] > 0)
    h = reg["rings"][index, step]
    out = np.full((*h.shape, 3), 40, np.uint8)
    out[on] = (80 + 170 * (h[on] / max(float(reg["rings"].max()), 1.0)).clip(0, 1))[:, None].astype(np.uint8)
    a = math.radians(reg["dir"])
    cv2.arrowedLine(out, (150, 150), (round(150 - 120 * math.sin(a)), round(150 - 120 * math.cos(a))), (0, 230, 255), 3, cv2.LINE_AA, tipLength=0.15)
    write_deg(out, reg["dir"], (150, 24 if math.cos(a) < 0 else 276), 0.9)
    return out


# ---------- 가상 사진 (연습 모드와 자체 점검) ----------

def fake_shot(name: str, poses: list[tuple[float, float, float]], k: dict, t: np.ndarray, table_z: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """부품을 poses(베이스 x, y mm, 각도 °)에 놓고 t 자리의 카메라로 찍은 (컬러, 깊이). 서로 가리는 것, 흔들림, 빈 점, 깊이가 안 찍히는 위아래를 넣는다."""
    v, u = np.mgrid[0:1024, 0:1280]
    ray = np.stack([(u - k["cx"]) / k["fx"], (v - k["cy"]) / k["fy"], np.ones(u.shape)], axis=-1) @ t[:3, :3].T
    depth = (table_z - t[2, 3]) / ray[..., 2]
    gy, gx = np.mgrid[-200:201, -200:201] / 5.0
    tops_ = shape(name, gx, gy)  # 0.2 mm 칸
    for x0, y0, deg in poses:
        cam = (np.array([x0, y0, table_z + 20]) - t[:3, 3]) @ t[:3, :3]
        cu, cv_ = round(cam[0] / cam[2] * k["fx"] + k["cx"]), round(cam[1] / cam[2] * k["fy"] + k["cy"])
        win = np.s_[max(0, cv_ - 170) : max(0, cv_ + 170), max(0, cu - 170) : max(0, cu + 170)]
        if not depth[win].size:
            continue
        a, d, c, s = ray[win].reshape(-1, 3), depth[win].copy(), math.cos(math.radians(deg)), math.sin(math.radians(deg))
        left = np.arange(len(a))
        for h in np.arange(51, 0, -0.4):  # 위에서 내려가며 처음 닿는 곳
            z = (table_z + h - t[2, 3]) / a[left, 2]
            x, y = t[0, 3] + a[left, 0] * z - x0, t[1, 3] + a[left, 1] * z - y0
            i, j = (np.clip(np.rint(q * 5), -200, 200).astype(int) + 200 for q in (x * c + y * s, -x * s + y * c))
            hit = tops_[j, i] >= h
            d.flat[left[hit]] = z[hit]
            left = left[~hit]
        depth[win] = np.minimum(depth[win], d)
    high = t[2, 3] + ray[..., 2] * depth - table_z
    color = cv2.cvtColor(np.clip(70 + high * 3.6, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    depth = depth + rng.normal(0, 0.14, depth.shape)
    depth[rng.random(depth.shape) < 0.05] = 0
    depth[:130], depth[790:] = 0, 0
    return color, depth.astype(np.float32)


FAKE_FACE = {"디스크": (14, 0), "고정자": (16, 0), "스텝모터": (23, 0), "경사블록": (12, 0), "물결블록": (10, 0), "S자블록": (16, 7), "박스": (24, 0), "육각기둥": (21, 0)}  # 가상 부품의 특이점 자리(0° 방향, mm)


def tray_poses(rng, gap: float = 100.0) -> list[tuple[float, float, float]]:
    """2줄 × 3칸, 방향은 무작위."""
    return [(300 + sx * gap / 2 + rng.uniform(-4, 4), -110 + sy * gap + rng.uniform(-4, 4), rng.uniform(-180, 180)) for sx in (1, -1) for sy in (1, 0, -1)]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    code = Path(__file__).resolve().parent.parent
    k, t = (json.loads((code / "robot" / n).read_text(encoding="utf-8")) for n in ("intrinsics.json", "T_base_cam.json"))
    t, table = np.array(t["T_base_cam"]), -119.0
    for name, (fx, fy) in FAKE_FACE.items():
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        rng = np.random.default_rng(3)
        scene = find_parts(fake_shot(name, [(330, -165, 180)], k, t, table, rng)[1], k, t)  # 특이점이 카메라 쪽을 봐야 가려지지 않는다
        part = scene["parts"][0]
        reg = {"경사블록": register_slope, "박스": register_edge, "육각기둥": register_edge}.get(name, register)(part, *cell_of(part, (330 - fx, -165 - fy)))
        assert reg["period"] == {"디스크": 180, "S자블록": 180, "박스": 180, "육각기둥": 60}.get(name, 360) and (name == "S자블록" or abs(wrap(reg["dir"] - 180, reg["period"])) < 3), (name, reg["dir"], reg["period"])
        errs, lost = [], 0
        for _ in range(4):
            poses = tray_poses(rng)
            scene = find_parts(fake_shot(name, poses, k, t, table, rng)[1], k, t)
            assert len(scene["parts"]) == 6, f"{name}: 6개를 놓았는데 {len(scene['parts'])}개를 찾았다"
            for part in scene["parts"]:
                got = measure(reg, part)
                true = min(poses, key=lambda q: math.dist(q[:2], part["mid"]))
                lost += got["deg"] is None
                if got["deg"] is not None:
                    errs.append(abs(wrap(got["deg"] - reg["dir"] + 180 - true[2], reg["period"])))
        assert errs and max(errs) < 3, f"{name}: 오차 {max(errs):.1f}°"
        print(f"통과: {name} 24개 중 {len(errs)}개 잼, 못 잼 {lost}개, 평균 오차 {np.mean(errs):.2f}°, 최대 {max(errs):.2f}°")


if __name__ == "__main__":
    main()
