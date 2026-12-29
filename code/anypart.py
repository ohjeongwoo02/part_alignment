"""어떤 부품이든 같은 방법으로 알아보고, 각도를 재고, 잡을 턱 각도를 고른다. 부품마다 다른 규칙이 없다. 학습하지 않는다.

알아보기와 각도: 바른 방향(앞이 0°)일 때의 높이 지도(refs/이름.npz)를 돌려 가며 지금 찍은 부품과 겹쳐 본다.
                가장 잘 겹치는 부품이 이름이고, 그때 돌린 각도가 부품 각도다.
잡을 각도:      턱 각도마다 세 턱이 닿는 크기를 계산해, 부품이 조금 돌아가도 제자리로 돌아오는 각도를 고른다.
새 부품:        바른 방향으로 놓고 찍은 사진 한 장에서 save_ref로 높이 지도를 만든다.
"""

import math
from pathlib import Path

import cv2
import numpy as np

REFS = Path(__file__).resolve().parent / "refs"
CELL_MM = 0.5            # 높이 지도 한 칸
HALF = 100               # 가운데에서 끝까지 칸 수 (50 mm)
LOW_MM = 8.0             # 사진에서 부품으로 보는 가장 낮은 높이 (part_angle.RISE_MM)
FULL_MM = 6.0            # 높이가 이만큼 다르면 완전히 다른 칸으로 본다
COST_MAX = 0.30          # 겹쳐 본 차이(0 똑같음 ~ 1 다름)가 이보다 크면 모르는 부품
FLAT_MM = 0.8            # 턱이 닿는 거리가 각도에 따라 이보다 덜 변하면 평평한 것으로 본다
GAP_MIN = 0.10           # 둘째로 비슷한 부품과 이만큼은 차이 나야 한다


def grid(x: np.ndarray, y: np.ndarray, h: np.ndarray) -> np.ndarray:
    """점들 → 높이 지도. 한 칸에 여러 점이면 가장 높은 것. 부품이 없는 칸은 0."""
    out = np.zeros((2 * HALF, 2 * HALF), np.float32)
    i, j = np.round(y / CELL_MM + HALF).astype(int), np.round(x / CELL_MM + HALF).astype(int)
    ok = (i >= 0) & (i < 2 * HALF) & (j >= 0) & (j < 2 * HALF)
    np.maximum.at(out, (i[ok], j[ok]), h[ok])
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # 드문드문 빈 칸을 메운다


def middle(x: np.ndarray, y: np.ndarray, h: np.ndarray) -> tuple[float, float]:
    """겹쳐 보기를 시작할 가운데. 정확하지 않아도 된다."""
    m = grid(x - x.mean(), y - y.mean(), h) > LOW_MM
    i, j = np.nonzero(m)
    return float(x.mean() + (j.mean() - HALF) * CELL_MM), float(y.mean() + (i.mean() - HALF) * CELL_MM)


def turned(ref: np.ndarray, deg: float, dx: float, dy: float) -> np.ndarray:
    """기준 지도를 deg만큼 반시계로 돌리고 (dx, dy) mm 옮긴다."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = np.array([[c, -s, HALF - c * HALF + s * HALF + dx / CELL_MM], [s, c, HALF - s * HALF - c * HALF + dy / CELL_MM]])
    return cv2.warpAffine(ref, m, ref.shape[::-1], flags=cv2.INTER_LINEAR)


def cost(seen: np.ndarray, ref: np.ndarray, deg: float, dx: float = 0.0, dy: float = 0.0) -> float:
    """두 지도가 얼마나 다른지. 0이면 똑같고 1이면 전혀 다르다. 둘 중 하나라도 부품이 있는 칸만 본다."""
    r = turned(ref, deg, dx, dy)
    on = (seen > LOW_MM) | (r > LOW_MM)
    return float(np.minimum(np.abs(seen - r)[on], FULL_MM).mean() / FULL_MM)


RADIUS = np.hypot(*(np.mgrid[0:2 * HALF, 0:2 * HALF] - HALF)).astype(int)


def feature(m: np.ndarray) -> np.ndarray:
    """칸마다 방향을 알려 주는 정도(0~1). 같은 거리의 다른 칸들과 높이가 다를수록 크다. 홈, 단자대, 모서리가 크고 둥근 몸통은 0이다."""
    ring = np.zeros(RADIUS.max() + 1, np.float32)
    for k in range(HALF):
        ring[k] = np.median(m[RADIUS == k])
    return np.minimum(np.abs(m - ring[RADIUS]), FULL_MM) / FULL_MM


def feature_cost(seen: np.ndarray, seen_w: np.ndarray, ref: np.ndarray, ref_w: np.ndarray, deg: float, dx: float, dy: float) -> float:
    """cost와 같지만 방향을 알려 주는 칸을 무겁게 본다. 각도를 잘게 맞출 때 쓴다."""
    r, w = turned(ref, deg, dx, dy), np.maximum(turned(ref_w, deg, dx, dy), seen_w)
    return float((np.minimum(np.abs(seen - r), FULL_MM) * w).sum() / (w.sum() * FULL_MM + 1e-6))


def sharpen(seen: np.ndarray, ref: np.ndarray, deg: float, dx: float, dy: float) -> float:
    """가운데는 두고 각도만 다시 잰다. 한 바퀴를 3°마다 보고 가장 좋은 곳에서 0.1°까지 줄인다."""
    sw, rw = feature(turned(seen, 0, -dx, -dy)), feature(ref)
    sw = turned(sw, 0, dx, dy)
    f = lambda d: feature_cost(seen, sw, ref, rw, d, dx, dy)
    best = min(np.arange(0, 360, 3.0), key=f)
    around = np.arange(best - 6, best + 6.01, 0.25)
    v = np.array([f(d) for d in around])
    k = int(v.argmin())
    a, b = max(0, k - 8), min(len(v), k + 9)  # 가장 낮은 곳 둘레 ±2°에 포물선을 맞춘다
    c2, c1, _ = np.polyfit(around[a:b] - around[k], v[a:b], 2)
    return float(around[k] + (np.clip(-c1 / (2 * c2), -1, 1) if c2 > 1e-6 else 0))


def fit(seen: np.ndarray, ref: np.ndarray) -> tuple[float, float, float, float]:
    """가장 잘 겹치는 (차이, 각도, dx, dy). 6°마다 훑고, 좋은 자리 넷에서 점점 잘게 찾는다."""
    rough = sorted((cost(seen, ref, d), d) for d in range(0, 360, 6))[:12]
    starts: list[float] = []
    for _, d in rough:
        if all(abs((d - s + 180) % 360 - 180) > 12 for s in starts):
            starts.append(d)
    best = (9.0, 0.0, 0.0, 0.0)
    for d in starts[:4]:
        now, at, step = cost(seen, ref, d), [float(d), 0.0, 0.0], [3.0, 1.0, 1.0]
        while step[0] > 0.05:
            better = False
            for k in range(3):
                for sign in (1, -1):
                    try_at = list(at)
                    try_at[k] += sign * step[k]
                    c = cost(seen, ref, *try_at)
                    if c < now:
                        now, at, better = c, try_at, True
            if not better:
                step = [v / 2 for v in step]
        if now < best[0]:
            best = (now, *at)
    return best


def save_ref(name: str, x: np.ndarray, y: np.ndarray, h: np.ndarray, preset: int, period: int) -> None:
    """바른 방향으로 놓인 부품의 점들로 기준을 만든다. (0, 0)이 놓을 때 맞출 가운데다. period는 몇 도 돌리면 같은 모습인지(한 방향뿐이면 360)."""
    m = grid(x, y, np.where(h > LOW_MM, h, 0))
    REFS.mkdir(exist_ok=True)
    np.savez_compressed(REFS / f"{name}.npz", map=m, period=period, preset=preset)


def load_refs() -> dict[str, dict]:
    return {p.stem: {"map": d["map"], "period": int(d["period"]), "preset": int(d["preset"])} for p in sorted(REFS.glob("*.npz")) for d in [np.load(p)]}


def recognize(thing: dict, refs: dict[str, dict]) -> dict:
    """이름, 가운데 x, y, 각도. 모르는 부품이거나 두 부품이 비슷하면 이유(why)만 돌려준다."""
    x, y, h = thing["px"], thing["py"], np.asarray(thing["h"])
    cx, cy = middle(x, y, h)
    seen = grid(x - cx, y - cy, h)
    found = {}
    for name, ref in refs.items():
        i, j = np.nonzero(ref["map"] > LOW_MM)  # 기준의 가운데와 겹치기 시작할 가운데는 다를 수 있다
        off = np.array([(HALF - j.mean()) * CELL_MM, (HALF - i.mean()) * CELL_MM])
        centred = turned(ref["map"], 0.0, *off)
        c, deg, dx, dy = fit(seen, centred)
        if c < COST_MAX:
            deg = sharpen(seen, centred, deg, dx, dy)
        a = math.radians(deg)
        back = np.array([math.cos(a) * off[0] - math.sin(a) * off[1], math.sin(a) * off[0] + math.cos(a) * off[1]])
        found[name] = {"cost": c, "deg": deg, "x": cx + dx + back[0], "y": cy + dy + back[1]}
    order = sorted(found, key=lambda n: found[n]["cost"])
    table = {n: round(found[n]["cost"], 3) for n in order}
    if not order or found[order[0]]["cost"] > COST_MAX:
        return {"why": f"아는 부품이 아닙니다. 겹쳐 본 차이: {table}", "table": table}
    if len(order) > 1 and found[order[1]]["cost"] - found[order[0]]["cost"] < GAP_MIN:
        return {"why": f"어느 부품인지 뚜렷하지 않습니다. 겹쳐 본 차이: {table}", "table": table}
    return {"name": order[0], **found[order[0]], "table": table, "why": ""}


def outline(x: np.ndarray, y: np.ndarray, h: np.ndarray, tip_up: float) -> np.ndarray:
    """손가락 끝 높이보다 높은 부분을 위에서 본 볼록한 테두리 점들(mm, 가운데 기준). 옆면의 흩어진 점은 지운다."""
    m = (grid(x - x.mean(), y - y.mean(), h) > tip_up).astype(np.uint8)
    cv2.drawContours(m, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, cv2.FILLED)  # 가운데 구멍은 메운다
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if len(stats) < 2:
        return np.empty((0, 2))
    i, j = np.nonzero(labels == 1 + int(np.argmax(stats[1:, 4])))
    p = cv2.convexHull(np.c_[j, i].astype(np.float32))[:, 0] * CELL_MM
    p -= (p.max(0) + p.min(0)) / 2
    q = np.vstack([p, p[:1]])
    return np.vstack([a + (b - a) * np.linspace(0, 1, max(2, int(np.hypot(*(b - a)) / 0.5)), endpoint=False)[:, None] for a, b in zip(q, q[1:])])


def close_on(edge: np.ndarray, jaw_deg: float, jaw_w: float) -> tuple[float, float]:
    """이 턱 각도로 끝까지 오므렸을 때 (가운데에서 턱까지 거리, 턱 면이 닿는 비율). 부품은 밀리지만 돌지는 않는다고 본다."""
    dirs = [np.array([math.cos(a), math.sin(a)]) for a in (math.radians(jaw_deg + 120 * k) for k in range(3))]

    def reach(c: np.ndarray) -> list[float]:
        out = []
        for u in dirs:
            q = edge - c
            along = (q @ u)[np.abs(q @ np.array([-u[1], u[0]])) < jaw_w / 2]
            out.append(float(along.max()) if along.size else 99.0)  # 한 턱이라도 빗나가면 빠져나간 것이다
        return out

    c, step = np.zeros(2), 4.0
    now = max(reach(c))
    while step > 0.1:
        tries = [(max(reach(c + step * np.array(d))), d) for d in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))]
        v, d = min(tries)
        if v < now - 1e-4:
            now, c = v, c + step * np.array(d)
        else:
            step /= 2
    flat = 0.0
    for u in dirs:
        q = edge - c
        across = (q @ np.array([-u[1], u[0]]))[(q @ u > now - 0.8) & (np.abs(q @ np.array([-u[1], u[0]])) < jaw_w / 2)]
        flat += float(np.ptp(across)) / jaw_w / 3 if across.size > 1 else 0.0
    return now, flat


def snap(jaws: list[float], edge: np.ndarray, deg: float) -> list[float]:
    """네모난 부품이면 가장 가까운 턱 면을 옆면과 나란히 맞춘다. 몇 도 어긋나게 잡으면 그만큼 부품이 돌아간다."""
    (_, _), (w, h), side = cv2.minAreaRect(edge.astype(np.float32))
    if cv2.contourArea(cv2.convexHull(edge.astype(np.float32))) < 0.9 * w * h:
        return jaws
    out = []
    for a in jaws:
        off = min(((side - deg - a - 120 * k + 45) % 90 - 45 for k in range(3)), key=abs)
        out.append(round((a + off if abs(off) < 10 else a) % 120, 1))
    return sorted(set(out))


def steady_jaws(edge: np.ndarray, deg: float, jaw_w: float) -> list[float]:
    """부품 방향(deg)에서 첫 턱까지의 각도 가운데 안 돌아가는 것들.

    턱은 닿는 크기가 작아지는 쪽으로 부품을 돌리며 오므라든다. 그래서 턱 각도에 따른 크기 곡선의 골짜기에서 잡으면 부품이 제자리로 돌아온다.
    곡선이 거의 평평하면(둥글거나 정사각형) 어느 쪽으로도 돌리지 않으므로, 턱 면이 넓게 닿는 각도를 고른다.
    """
    angles = np.arange(0, 120, 5)
    got = [close_on(edge, deg + a, jaw_w) for a in angles]
    r = np.array([np.median([got[(k + s) % len(got)][0] for s in (-1, 0, 1)]) for k in range(len(got))])  # 한 각도만 튀는 값은 버린다
    wave = np.fft.rfft(r)
    wave[3:] = 0  # 120° 안에서 두 번까지 오르내리는 큰 모양만 남긴다. 나머지는 사진 잡음이다
    curve = np.array([float(np.real(wave[0] / 24 + 2 * sum(wave[k] / 24 * np.exp(2j * np.pi * k * a / 120) for k in (1, 2)))) for a in range(120)])
    if np.ptp(curve) < FLAT_MM:
        flat = [g[1] for g in got]
        return snap([float(a) for a, f in zip(angles, flat) if f > max(flat) - 0.1], edge, deg)
    low = [a for a in range(120) if curve[a] <= curve[a - 1] and curve[a] <= curve[(a + 1) % 120]]
    return snap([float(a) for a in low if curve[a] < curve.min() + 0.3 * np.ptp(curve)], edge, deg)
