"""회전각을 재는 알고리즘 7가지를 같은 사진으로 돌려 각도, 오차, 걸린 시간을 비교한다. 둥근 부품과 네모난 부품에 모두 쓴다.

실행: python compare_angle.py                          가상 부품 7종으로 비교한다. 카메라가 없어도 된다
      python compare_angle.py demo 고정자 스텝모터     고른 가상 부품만 비교한다
      python compare_angle.py shoot                    실제 카메라로 찍으며 비교한다. 로봇에는 접속하지 않는다
      python compare_angle.py files 기준.tiff 새.tiff   찍어 둔 깊이 사진 2장을 비교한다
선택: --true 40          실제로 돌린 각도. 넣으면 오차도 나온다(files에서만. shoot는 찍을 때마다 묻는다)
      --period 180       몇 도 돌리면 같은 모양인지(90, 180, 360). 넣지 않으면 기준 사진에서 알아낸다
      --at 640,500       사진에 물체가 여러 개일 때 잴 물체의 픽셀(가로,세로). 두 사진이 다르면 --at 기준 --at 새것으로 두 번 넣는다
- shoot와 files에서는 기준 사진의 높이 지도 창이 열린다. 특이점(단자대, 홈, 커넥터)을 마우스로 끌어 네모로 고르고 Enter를 누른다. c를 누르면 드래그 방식만 빼고 비교한다
- 「원둘레 높이 비교」는 읽을 원과 자를 높이를 부품 모양에서 자동으로 정하고, 「드래그 특이점」은 고른 네모에서 정한다. 그다음 계산은 같다
- 각도는 기준 사진에서 얼마나 돌았는지다. 위에서 볼 때 반시계 방향이 +다(로봇 base와 같은 방향)
- 두 사진은 카메라를 움직이지 않고 찍어야 한다. 카메라가 돌아가면 그만큼 각도가 틀린다
- 시간은 알고리즘마다 20번 돌린 중앙값이다. 촬영과 높이 지도 만들기는 모두에게 똑같이 들어가므로 따로 적는다
결과: results/angle_compare.csv에 쌓이고, 마지막 비교 그림은 main/captures/compare/last.png
"""

import argparse
import csv
import json
import math
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "captures" / "compare"
LOG = HERE.parent / "results" / "angle_compare.csv"

GRID = 0.4  # 높이 지도 한 칸 mm
HALF = 125  # 높이 지도 반쪽 칸 수(±50 mm). 이보다 큰 부품은 재지 않는다
STEPS = 720  # 한 바퀴를 나누는 수(0.5°)
NEAR_CAMERA_MM = 250.0  # 이보다 가까운 점은 그리퍼다
RISE_MM = 8.0  # 작업대보다 이만큼 높은 곳을 부품으로 본다
LOW_MM = 3.0  # 드래그 방식이 읽는 가장 낮은 높이. 바닥 쪽 특이점(커넥터, 볼트 귀)도 고를 수 있게 RISE_MM보다 낮다
CUT = 0.35  # 부품 높이의 이 비율보다 낮은 곳(볼트 귀 등)은 잘라 낸다
REPEAT = 20
MATCH_MIN = 0.9  # 원둘레 일치 점수가 이보다 낮으면 못 잰 것으로 본다. 실제 사진 40장에서 맞은 사진은 0.93 이상, 잘리거나 가려진 사진은 0.8 아래였다
SAME_SHAPE = 0.95  # 기준을 스스로와 겹쳐 이 점수를 넘으면 그 각도에서 같은 모양으로 본다


def wrap(deg: float, period: float = 360.0) -> float:
    return (deg + period / 2) % period - period / 2


# ---------- 깊이 사진 → 높이 지도 (모든 알고리즘이 함께 쓴다) ----------

def table_frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """작업대 평면을 찾아 (회전 3×3, 평면 위의 한 점)을 돌려준다. z축이 카메라 쪽, x축이 사진의 오른쪽이다."""
    rng = np.random.default_rng(0)
    p = points[rng.choice(len(points), min(4000, len(points)), replace=False)]
    best = None
    for _ in range(150):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1.0:
            continue
        near = np.abs((p - a) @ (n / np.linalg.norm(n))) < 1.5
        if best is None or near.sum() > best.sum():
            best = near
    on = p[best]
    mid = on.mean(0)
    n = np.linalg.svd(on - mid, full_matrices=False)[2][2]
    n = n if n[2] < 0 else -n
    x = np.array([1.0, 0, 0]) - n[0] * n
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(n, x), n]), mid


def to_grid(points: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """점들을 mid가 가운데인 높이 지도로 옮긴다."""
    hmap = np.zeros((2 * HALF + 1, 2 * HALF + 1), np.float32)
    cell = np.rint((points[:, :2] - mid) / GRID).astype(int) + HALF
    np.maximum.at(hmap, (cell[:, 1], cell[:, 0]), points[:, 2].astype(np.float32))
    return cv2.medianBlur(cv2.morphologyEx(hmap, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), 3)  # 깊이가 빈 칸을 메운다


def trim(hmap: np.ndarray, cut: float) -> dict | None:
    """cut보다 높은 곳 중 가장 큰 덩어리만 남기고 무게중심을 구한다. 남는 것이 없으면 None."""
    _, labels, stats, centers = cv2.connectedComponentsWithStats((hmap > cut).astype(np.uint8))
    if len(stats) < 2:
        return None
    i = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    solid = (labels == i).astype(np.uint8)
    return {"h": hmap * solid, "solid": solid, "c": centers[i]}


def height_map(depth: np.ndarray, k: dict, at: tuple[int, int] | None = None) -> dict:
    """부품 하나를 찾아 위에서 본 높이 지도와 중심을 만든다. 찾지 못하면 SystemExit."""
    good = np.isfinite(depth) & (depth >= NEAR_CAMERA_MM)
    v, u = np.nonzero(good)
    if len(v) < 1000:
        raise SystemExit("깊이가 찍힌 점이 거의 없습니다.")
    z = depth[v, u].astype(float)
    p = np.stack([(u - k["cx"]) * z / k["fx"], (v - k["cy"]) * z / k["fy"], z], axis=1)
    r, origin = table_frame(p)
    p = (p - origin) @ r.T

    mask = np.zeros(depth.shape, np.uint8)
    high = p[:, 2] > RISE_MM
    mask[v[high], u[high]] = 1
    block = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, block), cv2.MORPH_OPEN, block)  # 메우기가 먼저다. 순서를 바꾸면 빈 점마다 구멍이 커져 중심이 밀린다
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    h, w = depth.shape
    whole = [i for i in range(1, len(stats)) if stats[i, 0] > 0 and stats[i, 1] > 0 and stats[i, 0] + stats[i, 2] < w and stats[i, 1] + stats[i, 3] < h]  # 사진 끝에 걸친 것은 그리퍼이거나 잘린 물체다
    if at is not None:
        pick = int(labels[at[1], at[0]])
        if pick == 0:
            raise SystemExit(f"픽셀 {at}에 부품이 없습니다.")
        if pick not in whole:
            raise SystemExit("부품이 사진 끝에서 잘렸습니다. 사진 가운데로 옮기세요.")
    else:
        inside = [i for i in whole if stats[i, 4] > 2000]
        if not inside:
            raise SystemExit("부품을 찾지 못했습니다. 부품이 사진 안에 모두 들어오는지 보세요.")
        if len(inside) > 1:
            raise SystemExit("물체가 여러 개 보입니다. 하나만 두거나 --at으로 잴 물체를 정하세요.")
        pick = inside[0]
    mine = p[labels[v, u] == pick]
    top = float(np.percentile(mine[:, 2], 95))
    mid = (mine[:, :2].min(0) + mine[:, :2].max(0)) / 2
    if np.ptp(mine[:, :2], axis=0).max() > 2 * HALF * GRID - 4:
        raise SystemExit("부품이 너무 큽니다(±50 mm 안에 들어와야 합니다).")

    part = trim(to_grid(mine, mid), CUT * top)
    if part is None:
        raise SystemExit("부품의 윗부분을 찾지 못했습니다.")
    near = (p[:, 2] > LOW_MM) & (p[:, 2] <= mine[:, 2].max()) & (np.abs(p[:, :2] - mid) < HALF * GRID).all(1)
    return part | {"top": top, "low": to_grid(p[near], mid)}


# ---------- 알고리즘. ready(기준)는 미리 한 번, measure(준비한 것, 새 사진)의 시간을 잰다. 못 재면 None ----------

def read_rings(img: np.ndarray, center, radii: np.ndarray) -> np.ndarray:
    """중심에서 반지름마다 한 바퀴 돌며 읽은 값. 행이 반지름, 열이 각도다."""
    th = np.arange(STEPS) * 2 * np.pi / STEPS
    x, y = center[0] + np.outer(radii, np.cos(th)) / GRID, center[1] + np.outer(radii, np.sin(th)) / GRID
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)


def rings(part: dict, radii: np.ndarray) -> np.ndarray:
    p = read_rings(part["h"], part["c"], radii)
    return p - p.mean(1, keepdims=True)


def peak(scores: np.ndarray, i: int) -> float:
    """가장 높은 칸의 양옆까지 써서 한 칸보다 잘게 구한 위치."""
    a, b, c = scores[i - 1], scores[i], scores[(i + 1) % len(scores)]
    return i + (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0.0)


def ring_scores(ref: np.ndarray, new: np.ndarray) -> np.ndarray:
    s = np.fft.irfft((np.conj(np.fft.rfft(ref)) * np.fft.rfft(new)).sum(0), STEPS)
    return s / (np.linalg.norm(ref) * np.linalg.norm(new) + 1e-9)


def box_of(part: dict):
    edge = max(cv2.findContours(part["solid"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    box = cv2.boxPoints(cv2.minAreaRect(edge))
    a, b = box[1] - box[0], box[2] - box[1]
    long, short = (a, b) if np.hypot(*a) >= np.hypot(*b) else (b, a)
    return math.degrees(math.atan2(long[1], long[0])), np.hypot(*long) * GRID, np.hypot(*short) * GRID


def ring_radii(ref: dict) -> np.ndarray:
    """읽을 반지름을 부품 모양에서 정한다. 네모난 부품은 윤곽을 가로지르는 원, 둥근 부품은 부품 위에만 있는 원."""
    _, long, short = box_of(ref)
    fill = ref["solid"].sum() * GRID**2 / (long * short)
    if long / short > 1.15 or fill > 0.9:  # 네모(정사각형 포함). 채워진 원은 0.79
        corner = math.hypot(long, short) / 2
        return np.arange(short / 2 + 2, max(long / 2 - 4, (short / 2 + corner) / 2), 0.5)
    r = np.arange(3, 50, 0.5)
    on = read_rings(ref["solid"].astype(np.float32), ref["c"], r).mean(1) > 0.99
    r = r[on]
    if len(r) < 5:
        raise SystemExit("둥근 부품에서 높이를 읽을 자리를 찾지 못했습니다.")
    return r[(r >= r[0] + 1.0) & (r <= r[-1] - 1.0)]  # 안팎 테두리는 깊이가 튀어서 뺀다


def ring_ready(ref):
    radii = ring_radii(ref)
    return radii, rings(ref, radii)


def ring_measure(state, new):
    s = ring_scores(state[1], rings(new, state[0]))
    return peak(s, int(s.argmax())) * 360 / STEPS if s.max() >= MATCH_MIN else None


def pick_ready(ref: dict) -> dict | None:
    """고른 네모(ref["box"], 지도 칸 x0 y0 x1 y1)에서 자를 높이, 읽을 반지름, 특이점 방향을 정한다. 쓸 수 없는 자리면 ValueError."""
    if ref.get("box") is None:
        return None
    x0, y0, x1, y1 = ref["box"]
    ys, xs = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    inside = ref["low"][ys, xs]
    inside = inside[inside > LOW_MM]
    if min(x1 - x0, y1 - y0) < 5 or len(inside) < 30:
        raise ValueError("너무 작거나 부품이 없는 자리입니다. 특이점 전체가 들어가게 끌어 주세요.")
    cut = max(LOW_MM, float(np.median(inside)) * 0.6)
    part = trim(ref["low"], cut)
    cx, cy = part["c"]
    if x0 <= cx <= x1 and y0 <= cy <= y1:
        raise ValueError("중심이 들어간 자리는 돌아도 그대로라 쓸 수 없습니다. 중심에서 떨어진 곳을 고르세요.")
    dist = np.hypot(xs - cx, ys - cy)
    every = np.arange(2, 50, 0.5)
    high = read_rings(part["h"], part["c"], every)
    on = (high > cut).mean(1)
    # 둥근 테두리는 깊이가 튀어서 뺀다: 1 mm 안팎에서 부품이 차지하는 비율이 크게 바뀌는 원
    keep = [i for i in range(2, len(every) - 2) if max(3, dist.min() * GRID) <= every[i] <= min(45, dist.max() * GRID) and abs(on[i - 2] - on[i + 2]) < 0.5]
    if len(keep) < 4:
        raise ValueError("읽을 원이 너무 적습니다. 조금 더 크게 고르세요.")
    # 같은 원의 보통 높이와 얼마나 다른지로 특이점의 방향과 높이 차이를 구한다
    ring = np.rint((dist * GRID - every[0]) / 0.5).astype(int)
    use = np.isin(ring, keep)
    diff = np.abs(part["h"][ys, xs][use] - np.median(high, axis=1)[ring[use]])
    gap = float(np.percentile(diff, 90))
    if gap < 1:
        raise ValueError(f"주변과 높이 차이가 {gap:.1f} mm뿐입니다. 1 mm 넘게 차이 나는 곳을 고르세요.")
    pull = np.where(diff > 1, diff, 0) / dist[use]
    toward = math.degrees(math.atan2((pull * (ys[use] - cy)).sum(), (pull * (xs[use] - cx)).sum()))
    return {"cut": cut, "radii": every[keep], "rings": rings(part, every[keep]), "gap": gap, "dir": toward}


def pick_measure(state, new):
    part = None if state is None else trim(new["low"], state["cut"])
    return None if part is None else ring_measure((state["radii"], state["rings"]), part)


def rect_measure(state, new):
    if state is None:
        return None
    deg, long, short = box_of(new)
    return deg - state if long / short >= 1.15 else None


def rect_ready(ref):
    deg, long, short = box_of(ref)
    return deg if long / short >= 1.15 else None


def moment_axis(part):
    """높이를 무게로 본 주축. 한쪽으로 치우친 정도(3차 모멘트)로 축의 앞뒤를 정한다."""
    y, x = np.nonzero(part["solid"])
    w = part["h"][y, x]
    x, y = x - np.average(x, weights=w), y - np.average(y, weights=w)
    xx, yy, xy = (w * x * x).sum(), (w * y * y).sum(), (w * x * y).sum()
    a = 0.5 * math.atan2(2 * xy, xx - yy)
    spread = math.hypot(xx - yy, 2 * xy) / (xx + yy)
    if spread < 0.01:
        return None
    along = x * math.cos(a) + y * math.sin(a)
    return math.degrees(a) + (180 if (w * along**3).sum() < 0 else 0)


def moment_measure(state, new):
    a = moment_axis(new)
    return None if state is None or a is None else a - state


def patch(part: dict, deg: float = 0.0) -> np.ndarray:
    """중심을 가운데로 옮기고 deg만큼 반시계로 돌린 높이 지도."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = np.array([[c, -s, 0], [s, c, 0]])
    m[:, 2] = HALF - m[:, :2] @ part["c"]
    return cv2.warpAffine(part["h"], m, (2 * HALF + 1, 2 * HALF + 1))


def spin_measure(ref, new):
    b = patch(new)
    b = b - b.mean()

    def score(deg):
        a = patch(ref, deg)
        return float(((a - a.mean()) * b).sum() / (a.std() + 1e-9))

    best = max(range(0, 360, 5), key=score)
    for step in (1.0, 0.2):
        best = max((best + i * step for i in range(-5, 6)), key=score)
    return best


def polar_image(part):
    return cv2.warpPolar(part["h"], (64, STEPS), tuple(map(float, part["c"])), HALF, cv2.WARP_POLAR_LINEAR)


def phase_measure(state, new):
    return cv2.phaseCorrelate(state, polar_image(new))[0][1] * 360 / STEPS


def cloud(part):
    import open3d as o3d

    y, x = np.nonzero(part["solid"])
    xyz = np.stack([(x - part["c"][0]) * GRID, (y - part["c"][1]) * GRID, part["h"][y, x]], axis=1)
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz)).voxel_down_sample(1.5)


def icp_measure(ref, new):
    """처음 각도를 30°마다 바꿔 12번 맞추고, 가장 잘 맞은 것을 쓴다(처음 각도가 멀면 엉뚱한 곳에 멈춘다)."""
    import open3d as o3d

    target, reg, best = cloud(new), o3d.pipelines.registration, None
    for deg in range(0, 360, 30):
        start = np.eye(4)
        start[:3, :3] = o3d.geometry.get_rotation_matrix_from_xyz((0, 0, math.radians(deg)))
        got = reg.registration_icp(ref, target, 4.0, start, reg.TransformationEstimationPointToPoint(), reg.ICPConvergenceCriteria(max_iteration=60))
        if best is None or (got.fitness - got.inlier_rmse / 4) > (best.fitness - best.inlier_rmse / 4):
            best = got
    return math.degrees(math.atan2(best.transformation[1, 0], best.transformation[0, 0]))


ALGOS = {
    "원둘레 높이 비교": (ring_ready, ring_measure),
    "드래그 특이점": (pick_ready, pick_measure),
    "긴 변(예전 지우개)": (rect_ready, rect_measure),
    "높이 모멘트": (moment_axis, moment_measure),
    "돌려 가며 겹치기": (lambda ref: ref, spin_measure),
    "극좌표 위상 상관": (polar_image, phase_measure),
    "점군 맞추기(ICP)": (cloud, icp_measure),
}


# ---------- 비교 ----------

def timed(f, repeat: int = REPEAT):
    """(결과, 걸린 시간 ms의 중앙값). 첫 번째는 준비 시간이 섞이므로 버린다."""
    f()
    spent = []
    for _ in range(repeat):
        t = time.perf_counter()
        out = f()
        spent.append((time.perf_counter() - t) * 1000)
    return out, statistics.median(spent)


def same_after(p: np.ndarray) -> int:
    s = ring_scores(p, p)
    return next((d for d in (90, 180) if s[d * STEPS // 360] > SAME_SHAPE), 360)


def find_period(ref: dict, picked: dict | None = None) -> int:
    """몇 도 돌리면 같은 모양인지. 고른 특이점으로 더 넓게 구분되면 그것을 쓴다(자동 방식이 앞뒤를 틀리면 오차로 나오게)."""
    return max(same_after(rings(ref, ring_radii(ref))), same_after(picked["rings"]) if picked else 0)


def ready_all(ref: dict) -> dict:
    out = {}
    for name, (ready, _) in ALGOS.items():
        try:
            out[name] = ready(ref)
        except ImportError:
            print(f"{name}: open3d가 없어 뺍니다. 쓰려면 pip install open3d")
    return out


def compare(states: dict, new: dict, period: int, true: float | None, repeat: int = REPEAT) -> list[dict]:
    rows = []
    for name, state in states.items():
        deg, ms = timed(lambda: ALGOS[name][1](state, new), repeat)
        deg = None if deg is None else wrap(deg, period)
        rows.append({"name": name, "deg": deg, "ms": ms, "err": None if deg is None or true is None else abs(wrap(deg - true, period))})
    return rows


def pad(text: str, width: int) -> str:
    """한글은 두 칸을 차지하므로 화면 폭으로 맞춘다."""
    return text + " " * max(0, width - sum(2 if ord(c) > 0x1100 else 1 for c in text))


def show(rows: list[dict], prep_ms: float, shot_s: float | None) -> None:
    print(f"\n{pad('알고리즘', 20)}{pad('잰 각도', 12)}{pad('오차', 10)}{pad('계산 시간', 14)}{'사진부터 각도까지' if shot_s is not None else '높이 지도 + 계산'}")
    for r in rows:
        total = (shot_s or 0) + (prep_ms + r["ms"]) / 1000
        print(pad(r["name"], 20) + pad("못 잼" if r["deg"] is None else f"{r['deg']:.1f}°", 12) + pad("-" if r["err"] is None else f"{r['err']:.1f}°", 10) + pad(f"{r['ms'] / 1000:.4f}초", 14) + f"{total:.3f}초")
    print(f"함께 쓰는 시간: 높이 지도 만들기 {prep_ms / 1000:.3f}초" + (f", 촬영 {shot_s:.2f}초" if shot_s is not None else ""))


def save(rows: list[dict], label: str, period: int, true, prep_ms: float, shot_s) -> None:
    LOG.parent.mkdir(exist_ok=True)
    fresh = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8-sig" if fresh else "utf-8") as f:
        w = csv.writer(f)
        if fresh:
            w.writerow(["time", "photo", "algorithm", "angle_deg", "true_deg", "error_deg", "period_deg", "algorithm_ms", "height_map_ms", "capture_s"])
        for r in rows:
            num = lambda x, n: "" if x is None else round(x, n)
            w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), label, r["name"], num(r["deg"], 2), num(true, 2), num(r["err"], 2), period, num(r["ms"], 3), num(prep_ms, 1), num(shot_s, 2)])


def map_image(hmap: np.ndarray, zoom: int) -> np.ndarray:
    img = cv2.applyColorMap((hmap / max(hmap.max(), 1) * 255).astype(np.uint8), cv2.COLORMAP_BONE)
    return cv2.resize(img, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)


def picture(ref: dict, new: dict, rows: list[dict], picked: dict | None) -> None:
    """높이 지도 두 장(왼쪽 기준, 오른쪽 새 사진)에 읽은 원과 잰 방향을 그린다. 원둘레 방법은 빨강, 드래그 방식은 노랑.

    노란 화살표는 고른 특이점을 가리켜야 한다. 새 사진에서도 그러면 제대로 잰 것이다."""
    got, tiles = {r["name"]: r["deg"] for r in rows}, []
    for part, first in ((ref, True), (new, False)):
        img = map_image(part["low"], 2)
        marks = [(part["c"], ring_radii(ref), 0.0, "원둘레 높이 비교", (60, 60, 255))]
        cut = trim(part["low"], picked["cut"]) if picked else None
        if cut:
            marks.append((cut["c"], picked["radii"], picked["dir"], "드래그 특이점", (0, 220, 255)))
        for c, radii, start, name, color in marks:
            c = tuple(int(q) for q in (c * 2).round())
            for r in (radii[0], radii[-1]):
                cv2.circle(img, c, round(r / GRID * 2), color, 1, cv2.LINE_AA)
            deg = 0.0 if first else got[name]
            if deg is not None:  # 못 쟀으면 화살표를 그리지 않는다
                a = math.radians(start + deg)
                cv2.arrowedLine(img, c, (round(c[0] + 200 * math.cos(a)), round(c[1] + 200 * math.sin(a))), color, 2, cv2.LINE_AA)
        if first and picked:
            x0, y0, x1, y1 = (2 * v for v in ref["box"])
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 220, 255), 2)
        tiles.append(cv2.flip(img, 0))  # 지도는 y가 위쪽이다
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", np.hstack(tiles))[1].tofile(OUT / "last.png")


def run_pair(ref: dict, states: dict, depth: np.ndarray, k: dict, at, period: int, true, label: str, shot_s=None) -> list[dict]:
    new, prep_ms = timed(lambda: height_map(depth, k, at), 5)
    rows = compare(states, new, period, true)
    show(rows, prep_ms, shot_s)
    save(rows, label, period, true, prep_ms, shot_s)
    picture(ref, new, rows, states["드래그 특이점"])
    return rows


def drag(ref: dict) -> None:
    """기준 높이 지도를 창에 띄우고 특이점을 끌어서 고르게 한다. 쓸 수 있는 자리를 고르면 ref["box"]에 넣는다."""
    zoom, title = 3, "Drag feature, then Enter (c = skip)"  # 창 제목은 한글이 깨진다
    print("높이 지도 창에서 특이점(단자대, 홈, 커넥터)을 마우스로 끌어 고르고 Enter를 누르세요. 드래그 방식을 빼려면 c를 누르세요.")
    while True:
        x, y, w, h = cv2.selectROI(title, cv2.flip(map_image(ref["low"], zoom), 0), showCrosshair=False, printNotice=False)
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        if w == 0 or h == 0:
            ref["box"] = None
            print("드래그 방식은 빼고 비교합니다.")
            return
        last = 2 * HALF
        ref["box"] = (x // zoom, last - min(last, (y + h) // zoom), min(last, (x + w) // zoom), last - y // zoom)  # 창은 위아래가 뒤집혀 있다
        try:
            got = pick_ready(ref)
        except ValueError as e:
            print(e)
            continue
        turn = same_after(got["rings"])
        print(f"주변과 높이 차이 {got['gap']:.1f} mm, 읽을 원 반지름 {got['radii'][0]:.1f}~{got['radii'][-1]:.1f} mm, 자를 높이 {got['cut']:.1f} mm")
        # 몸체까지 넓게 고르면 낮은 특이점이 잘려 나가 구분 범위가 줄어든다
        print("한 바퀴 전체에서 방향을 구분합니다." if turn == 360 else f"주의: {turn}° 돌아간 것은 구분하지 못합니다. 한쪽에만 특이점이 있는 부품이면 그 부분만 좁게 다시 고르세요.")
        if input("이대로 쓰려면 Enter, 다시 고르려면 r > ").strip().lower() != "r":
            return


# ---------- 가상 부품 ----------

def shape(name: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    r = np.hypot(x, y)
    if name == "디스크":
        return np.where(r > 20, 0, np.where(r < 4, 0, np.where(np.abs(y) < 5, 22, 30))).astype(float)
    if name == "고정자":
        h = np.where((r <= 20) & (r >= 13), 26.0, 0.0)
        for a in (0, 120, 240):  # 볼트 귀
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            u, v = x * c + y * s, -x * s + y * c
            h[(h == 0) & (r > 19) & (u > 0) & (u < 26.5) & (np.abs(v) < (6 if a == 0 else 4))] = 5
        h[(x > 13.2) & (x < 18.7) & (np.abs(y) < 7)] = 36
        return h
    if name == "스텝모터":  # cad/align_parts.py의 치수. 커넥터는 바닥 쪽 한 곳뿐이다
        h = np.where((np.abs(x) <= 20) & (np.abs(y) <= 20) & (np.abs(x) + np.abs(y) <= 36), 34.0, 0.0)
        h[r <= 11], h[r <= 2.5] = 36, 50
        h[(x > 20) & (x < 26) & (np.abs(y) < 8)] = 10
        return h
    if name == "물결블록":  # 윗면이 옆에서 볼 때 S자(높이 17~27). 0° 쪽이 높다
        return np.where((np.abs(x) <= 20) & (np.abs(y) <= 20), 22 + 5 * np.sin(np.pi * x / 20), 0.0)
    if name == "S자블록":  # 윤곽이 위에서 볼 때 S자. 윗면은 평평하다
        return np.where((np.abs(x) <= 22) & (np.abs(y - 10 * np.sin(np.pi * x / 22)) <= 7), 25.0, 0.0)
    if name == "박스":
        return np.where((np.abs(x) <= 25) & (np.abs(y) <= 20), 30.0, 0.0)
    if name == "육각기둥":  # 마주 보는 면 사이 44. 0° 쪽이 면이다. 속은 비었다
        out = np.max([np.abs(x * math.cos(a) + y * math.sin(a)) for a in np.radians((0, 60, 120))], axis=0)
        return np.where(out > 22, 0.0, np.where(out < 17, 4.0, 32.0))
    if name == "경사블록":  # 40×40×30에서 0° 쪽 윗모서리를 45°로 깎은 것
        return np.where((np.abs(x) <= 20) & (np.abs(y) <= 20), np.minimum(30.0, 34.0 - x), 0.0)
    h = np.where((np.abs(x) <= 30) & (np.abs(y) <= 10), 20.0, 0.0)
    if name == "직육면체+홈":
        h[(h > 0) & (x > 16) & (x < 24)] = 12
    return h


def fake_depth(name: str, deg: float, xy: tuple[float, float], k: dict, rng, high: float = 515.0) -> np.ndarray:
    """위에서 내려다본 깊이 사진. 옆면 가림, 흔들림 0.14 mm, 빈 점 5%를 넣는다."""
    v, u = np.mgrid[0:1024, 0:1280]
    dx, dy = (u - k["cx"]) / k["fx"], -(v - k["cy"]) / k["fy"]
    depth = np.full(u.shape, high)
    y0, x0 = round(k["cy"] - xy[1] / high * k["fy"]), round(k["cx"] + xy[0] / high * k["fx"])
    win = np.s_[max(0, y0 - 150) : y0 + 150, max(0, x0 - 150) : x0 + 150]
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    part, open_ = np.full(depth[win].shape, high), np.ones(depth[win].shape, bool)
    for z in np.arange(high - 51, high, 0.25):  # 카메라에서 내려가며 처음 닿는 곳
        x, y = dx[win] * z - xy[0], dy[win] * z - xy[1]
        hit = open_ & (shape(name, x * c + y * s, -x * s + y * c) >= high - z) & (high - z > 0)
        part[hit], open_[hit] = z, False
    depth[win] = part
    depth += rng.normal(0, 0.14, depth.shape)
    depth[rng.random(depth.shape) < 0.05] = 0
    return depth.astype(np.float32)


# 이름: (구분할 범위, 고를 특이점의 [중심까지 거리, 네모 반쪽] mm. 특이점은 모두 0° 쪽에 있다)
PARTS = {"디스크": (180, 14, 5), "고정자": (360, 16, 7), "직육면체": (180, 27, 7), "직육면체+홈": (360, 20, 6), "스텝모터": (360, 23, 6), "물결블록": (360, 10, 4), "S자블록": (180, 17, 4)}


def summary(every: list[list[dict]]) -> None:
    print(f"{pad('알고리즘', 20)}{pad('평균 오차', 12)}{pad('최대 오차', 12)}{pad('못 잼', 8)}{pad('5° 넘게 틀림', 14)}계산 시간")
    for rows in zip(*every):
        err = [r["err"] for r in rows if r["err"] is not None]
        ok = [e for e in err if e <= 5]
        print(pad(rows[0]["name"], 20) + pad(f"{statistics.mean(ok):.2f}°" if ok else "-", 12) + pad(f"{max(ok):.2f}°" if ok else "-", 12) + pad(f"{len(rows) - len(err)}/{len(rows)}", 8) + pad(f"{len(err) - len(ok)}/{len(rows)}", 14) + f"{statistics.median(r['ms'] for r in rows) / 1000:.4f}초")
    print("평균과 최대 오차는 못 잰 것과 5° 넘게 틀린 것을 뺀 값이다")


def demo(k: dict, names: list[str], count: int = 10) -> None:
    for name in names or PARTS:
        rng = np.random.default_rng(1)
        period, away, half = PARTS[name]
        ref = height_map(fake_depth(name, 0, (0, 0), k, rng), k)
        mid = np.array([ref["c"][0] + away / GRID, ref["c"][1]])
        ref["box"] = tuple(int(v) for v in np.r_[mid - half / GRID, mid + half / GRID].round())
        states, every, prep = ready_all(ref), [], []
        assert find_period(ref, states["드래그 특이점"]) == period, name
        assert abs(wrap(states["드래그 특이점"]["dir"])) < 5, f"{name}: 특이점 방향이 틀렸다"
        for _ in range(count):
            true = float(rng.uniform(0, 360))
            depth = fake_depth(name, true, tuple(rng.uniform(-15, 15, 2)), k, rng)
            new, ms = timed(lambda: height_map(depth, k), 1)
            prep.append(ms)
            every.append(compare(states, new, period, true, 5))
        print(f"\n[{name}] {count}번, {period}° 안에서 구분해야 함. 높이 지도 만들기 {statistics.median(prep) / 1000:.3f}초")
        summary(every)
        for i in (0, 1):
            if (name, i) != ("스텝모터", 0):  # 자동 방식은 커넥터를 잘라 내서 앞뒤를 구분하지 못한다
                assert all(rows[i]["err"] is not None and rows[i]["err"] < 2 for rows in every), f"{name}: {every[0][i]['name']}의 오차가 2°를 넘거나 못 쟀다"


# ---------- 실제 사진 ----------

def read_depth(path: str) -> np.ndarray:
    depth = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)  # 한글 경로도 읽는다
    if depth is None or depth.ndim != 2:
        raise SystemExit(f"깊이 사진이 아닙니다: {path}")
    return depth


def shoot(k: dict, period: int | None) -> None:
    from mecheye.area_scan_3d_camera import Camera, Frame2DAnd3D
    from mecheye.area_scan_3d_camera_utils import find_and_connect
    from mecheye.shared import show_error

    camera = Camera()
    if not find_and_connect(camera):
        raise SystemExit("카메라에 연결하지 못했습니다.")

    def take(tag: str) -> tuple[np.ndarray, float, str]:
        t, frame = time.perf_counter(), Frame2DAnd3D()
        status = camera.capture_2d_and_3d(frame)
        if not status.is_ok():
            show_error(status)
            raise SystemExit("촬영하지 못했습니다.")
        depth = frame.frame_3d().get_depth_map().data().copy()
        spent = time.perf_counter() - t
        OUT.mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime("%Y%m%d_%H%M%S_") + tag
        cv2.imencode(".tiff", depth)[1].tofile(OUT / f"{name}_depth.tiff")
        cv2.imencode(".png", frame.frame_2d().get_color_image().data())[1].tofile(OUT / f"{name}_color.png")
        return depth, spent, name

    try:
        while True:
            input("부품 하나를 0° 방향으로 놓고 Enter > ")
            try:
                ref = height_map(take("ref")[0], k)
                ring_radii(ref)  # 읽을 원이 없는 부품이면 여기서 알리고 다시 찍는다
                break
            except SystemExit as e:
                print(e)
        drag(ref)
        states, every = ready_all(ref), []
        period = period or find_period(ref, states["드래그 특이점"])
        print(f"기준을 저장했습니다. {period}° 돌리면 같은 모양으로 봅니다(다르면 --period로 정하세요).")
        while (typed := input("\n부품을 돌려 놓고 실제 각도를 넣으세요(모르면 Enter, 끝내려면 q) > ").strip()) != "q":
            try:
                true = float(typed) if typed else None
                depth, spent, name = take("new")
                rows = run_pair(ref, states, depth, k, None, period, true, name, spent)
                if true is not None:
                    every.append(rows)
            except ValueError:
                print("각도는 숫자로 넣으세요. 예: 40")
            except SystemExit as e:  # 한 번 실패해도 기준은 그대로 두고 다시 찍는다
                print(e)
        if every:
            print(f"\n[모아 보기] 실제 각도를 넣은 {len(every)}번")
            summary(every)
    finally:
        camera.disconnect()
    print(f"그림(마지막): {OUT / 'last.png'}\n기록: {LOG}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("mode", nargs="?", choices=("demo", "shoot", "files"), default="demo")
    a.add_argument("photos", nargs="*")
    a.add_argument("--true", type=float)
    a.add_argument("--period", type=int, choices=(90, 180, 360))
    a.add_argument("--at", action="append", type=lambda s: tuple(int(x) for x in s.split(",")))
    o = a.parse_args()
    k = json.loads((HERE.parent / "robot" / "intrinsics.json").read_text(encoding="utf-8"))
    if o.mode == "demo":
        if set(o.photos) - set(PARTS):
            a.error(f"demo 뒤에는 {', '.join(PARTS)} 중에서 넣으세요")
        demo(k, o.photos)
    elif o.mode == "shoot":
        shoot(k, o.period)
    else:
        if len(o.photos) != 2:
            a.error("files 뒤에 기준 사진과 새 사진을 하나씩 넣으세요")
        at = o.at or [None]
        ref = height_map(read_depth(o.photos[0]), k, at[0])
        drag(ref)
        states = ready_all(ref)
        period = o.period or find_period(ref, states["드래그 특이점"])
        print(f"{period}° 돌리면 같은 모양으로 봅니다.")
        run_pair(ref, states, read_depth(o.photos[1]), k, at[-1], period, o.true, Path(o.photos[1]).name)
        print(f"그림: {OUT / 'last.png'}\n기록: {LOG}")


if __name__ == "__main__":
    main()
