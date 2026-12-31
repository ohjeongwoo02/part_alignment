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
TURN_GAP_MM = 1.0        # 다른 방향으로 놓였다고 볼 때보다 높이가 이만큼은 더 잘 맞아야 한다 (두 방향이 다르게 보일 곳의 평균)
TURN_MIN = 40            # 두 방향이 다르게 보일 곳이 이 칸 수(10 mm²)보다 적게 보이면 방향을 정하지 않는다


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


def soft(m: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(m, (0, 0), 1.2)


def visible(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """사진에 점이 찍힌 칸. 부품 몸통에 가려 안 찍힌 칸은 False다. x, y는 부품과 둘레 바닥의 모든 점."""
    out = np.zeros((2 * HALF, 2 * HALF), np.uint8)
    i, j = np.round(y / CELL_MM + HALF).astype(int), np.round(x / CELL_MM + HALF).astype(int)
    ok = (i >= 0) & (i < 2 * HALF) & (j >= 0) & (j < 2 * HALF)
    out[i[ok], j[ok]] = 1
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0  # 드문드문 빈 칸은 잡음이라 메운다


def cost(seen: np.ndarray, ref: np.ndarray, deg: float, dx: float = 0.0, dy: float = 0.0, known: np.ndarray | None = None) -> float:
    """두 지도가 얼마나 다른지. 0이면 똑같고 1이면 전혀 다르다. 둘 중 하나라도 부품이 있는 칸만 본다. 가려서 안 보인 칸(known이 False)은 세지 않는다."""
    r = turned(ref, deg, dx, dy)
    on = (seen > LOW_MM) | (r > LOW_MM)
    if known is not None:
        on &= known
    if not on.any():
        return 1.0
    return float(np.minimum(np.abs(seen - r)[on], FULL_MM).mean() / FULL_MM)


RINGS = np.arange(4.0, 45.0, 1.0)  # 각도를 다듬을 때 읽는 원의 반지름(mm)
STEPS = 1440                       # 한 바퀴를 나누는 수 (0.25°)
SPIN = np.arange(STEPS) * 2 * math.pi / STEPS


def rings(m: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """(dx, dy) mm를 중심으로 원둘레를 따라 읽은 값. 행이 반지름, 열이 각도다. 어느 각도나 같은 방법으로 읽어 한쪽으로 끌리지 않는다."""
    x = HALF + (dx + RINGS[:, None] * np.cos(SPIN)) / CELL_MM
    y = HALF + (dy + RINGS[:, None] * np.sin(SPIN)) / CELL_MM
    return cv2.remap(m.astype(np.float32), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)


def sharpen(seen: np.ndarray, ref: np.ndarray, deg: float, dx: float, dy: float, known: np.ndarray | None = None) -> float:
    """fit이 찾은 각도 둘레 ±9°에서 각도만 잘게 다시 잰다.

    같은 원 위의 높이끼리만 비교하고, 원마다 높이가 많이 바뀌는 곳(홈, 단자대, 모서리)을 무겁게 본다. 둥근 몸통은 어느 각도나 같아 무게가 거의 없다.
    """
    seen, ref = soft(seen), soft(ref)
    r = rings(ref, 0, 0)
    weight = np.minimum(np.abs(r - np.median(r, axis=1, keepdims=True)), FULL_MM) / FULL_MM
    weight = cv2.dilate(weight, np.ones((1, 25), np.uint8)) * RINGS[:, None]  # 바뀌는 곳의 바로 옆(±3°)까지 본다. 바깥 원일수록 각도를 잘 알려 준다
    level = np.median(r, axis=1)  # 둥근 테두리에 걸친 원은 뺀다. 칸의 계단 무늬가 90°마다 똑같아 그쪽으로 끌린다(12/30)
    weight[np.maximum(np.abs(np.gradient(level)) * 2, np.abs(np.diff(level, prepend=level[0]))) > 2] = 0
    if not weight.any():
        return deg
    mask = np.ones(seen.shape, np.float32) if known is None else known.astype(np.float32)
    shifts = np.arange(round((deg - 9) * STEPS / 360), round((deg + 9) * STEPS / 360) + 1)

    row, col = np.nonzero(weight > 0.1 * weight.max())  # 방향을 알려 주는 점만 비교한다
    height, heavy, turn = r[row, col], weight[row, col], (col[None, :] + shifts[:, None]) % STEPS

    def curve(x: float, y: float) -> np.ndarray:
        a, m = rings(seen, x, y), rings(mask, x, y) > 0.99
        w = heavy * m[row, turn]
        return (np.minimum(np.abs(a[row, turn] - height), FULL_MM) * w).sum(1) / (w.sum(1) + 1e-6)

    best = curve(dx, dy)  # 가운데는 fit이 몸통 전체로 맞춘 것을 그대로 쓴다. 단자대만 보고 옮기면 각도와 헷갈린다
    k = int(best.argmin())
    a, b = max(0, k - 6), min(len(best), k + 7)  # 가장 낮은 곳 둘레 ±1.5°에 포물선을 맞춘다
    c2, c1, _ = np.polyfit(np.arange(a, b) - k, best[a:b], 2)
    return float((shifts[k] + (np.clip(-c1 / (2 * c2), -4, 4) if c2 > 1e-9 else 0)) * 360 / STEPS)


def versus(seen: np.ndarray, ref: np.ndarray, a: tuple, b: tuple, known: np.ndarray | None) -> float:
    """a 방향이 b 방향보다 얼마나 잘 맞는지(mm). 두 방향의 높이가 서로 다르게 보여야 할 곳만 비교한다. 그런 곳이 가려졌으면 0."""
    ra, rb = turned(ref, *a[1:]), turned(ref, *b[1:])
    on = np.abs(ra - rb) > 4
    if known is not None:
        on &= known
    on = cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0  # 테두리의 가는 줄은 자리가 조금 어긋난 것이라 뺀다
    if on.sum() < TURN_MIN:
        return 0.0
    miss = lambda m: float(np.minimum(np.abs(seen - m)[on], FULL_MM).mean())
    return miss(rb) - miss(ra)


def fit(seen: np.ndarray, ref: np.ndarray, period: float = 360, known: np.ndarray | None = None) -> tuple[float, float, float, float, float]:
    """가장 잘 겹치는 (차이, 각도, dx, dy)와, 둘째로 그럴듯한 방향보다 얼마나 잘 맞는지(mm). 6°마다 훑고, 좋은 자리 넷에서 점점 잘게 찾는다."""
    rough = sorted((cost(seen, ref, d, known=known), d) for d in range(0, 360, 6))
    starts: list[float] = []
    for _, d in rough:
        if all(abs((d - s + 180) % 360 - 180) > 12 for s in starts):
            starts.append(d)
    # 네모난 부품은 90°씩 돌린 자리가 다 비슷하므로, 가장 좋은 자리에서 90°씩 돌린 곳도 꼭 본다
    def down(d: float, dx: float = 0.0, dy: float = 0.0) -> tuple:
        now, at, step = cost(seen, ref, d, dx, dy, known=known), [float(d), dx, dy], [3.0, 1.0, 1.0]
        while step[0] > 0.05:
            better = False
            for k in range(3):
                for sign in (1, -1):
                    try_at = list(at)
                    try_at[k] += sign * step[k]
                    c = cost(seen, ref, *try_at, known=known)
                    if c < now:
                        now, at, better = c, try_at, True
            if not better:
                step = [v / 2 for v in step]
        return now, *at

    ends = [down(d) for d in dict.fromkeys([*starts[:4], *((rough[0][1] + q) % 360 for q in (90, 180, 270))])]
    # 자리가 몇 mm 어긋난 채 멈춘 방향이 있으면 엉뚱한 방향이 이긴다(12/30, 사진 끝의 모터를 90° 틀리게 읽었다). 네 방향 모두 둘레 ±3 mm를 훑고 다시 찾는다
    if min(ends)[0] < COST_MAX + 0.05:
        _, d, x, y = min(ends)
        for q in (0, 90, 180, 270):
            ends.append(down(*min((cost(seen, ref, d + q, x + i, y + j, known=known), d + q, x + i, y + j) for i in (-3.0, -1.5, 0.0, 1.5, 3.0) for j in (-3.0, -1.5, 0.0, 1.5, 3.0))[1:]))
        ends = [e for k, e in enumerate(ends) if not any(abs((e[1] - f[1] + 180) % 360 - 180) < 15 and (f[0], j) < (e[0], k) for j, f in enumerate(ends) if j != k)]  # 같은 방향끼리는 가장 잘 맞는 것만 남긴다
    ends = [e for e in ends if e[0] < min(ends)[0] + 0.15]
    far = lambda e, f: abs((e[1] - f[1] + period / 2) % period - period / 2) > 15
    lead = lambda e: min((versus(seen, ref, e, f, known) for f in ends if far(e, f)), default=9.0)
    leads = [lead(e) for e in ends]
    best = max(range(len(ends)), key=lambda i: (round(leads[i], 1), -ends[i][0]))
    if ends[best][0] > min(ends)[0] + 0.02:  # 앞을 알려 주는 곳만 본 답과 전체를 본 답이 다르다. 모른다고 한다
        return *ends[best], 0.0
    return *ends[best], leads[best]


def save_ref(name: str, x: np.ndarray, y: np.ndarray, h: np.ndarray, preset: int, period: int, label: str = "") -> None:
    """바른 방향으로 놓인 부품의 점들로 기준을 만든다. (0, 0)이 놓을 때 맞출 가운데다. period는 몇 도 돌리면 같은 모습인지(한 방향뿐이면 360)."""
    m = grid(x, y, np.where(h > LOW_MM, h, 0))
    REFS.mkdir(exist_ok=True)
    np.savez_compressed(REFS / f"{name}.npz", map=m, period=period, preset=preset, label=label or name)


def load_refs() -> dict[str, dict]:
    return {p.stem: {"map": d["map"], "period": int(d["period"]), "preset": int(d["preset"]), "label": str(d["label"]) if "label" in d else p.stem} for p in sorted(REFS.glob("*.npz")) for d in [np.load(p)]}


def recognize(thing: dict, refs: dict[str, dict]) -> dict:
    """이름, 가운데 x, y, 각도. 모르는 부품이거나 두 부품이 비슷하면 이유(why)만 돌려준다."""
    x, y, h = thing["px"], thing["py"], np.asarray(thing["h"])
    cx, cy = middle(x, y, h)
    seen = grid(x - cx, y - cy, h)
    known = visible(thing["ax"] - cx, thing["ay"] - cy) if "ax" in thing else None
    clear = None if known is None else cv2.erode(known.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    found = {}
    for name, ref in refs.items():
        i, j = np.nonzero(ref["map"] > LOW_MM)  # 기준의 가운데와 겹치기 시작할 가운데는 다를 수 있다
        off = np.array([(HALF - j.mean()) * CELL_MM, (HALF - i.mean()) * CELL_MM])
        centred = turned(ref["map"], 0.0, *off)
        # 살짝 흐려서 겹쳐 본다. 그대로 겹치면 0°, 90°처럼 칸이 딱 맞는 각도만 또렷해 그쪽으로 끌린다(12/30, 스테이터 83°를 90°로 쟀다)
        c, deg, dx, dy, lead = fit(soft(seen), soft(centred), ref["period"], clear)
        if c < COST_MAX:
            deg = sharpen(seen, centred, deg, dx, dy, known)
        a = math.radians(deg)
        back = np.array([math.cos(a) * off[0] - math.sin(a) * off[1], math.sin(a) * off[0] + math.cos(a) * off[1]])
        found[name] = {"cost": c, "lead": lead, "deg": deg, "x": cx + dx + back[0], "y": cy + dy + back[1]}
    order = sorted(found, key=lambda n: found[n]["cost"])
    table = {n: round(found[n]["cost"], 3) for n in order}
    if not order or found[order[0]]["cost"] > COST_MAX:
        return {"why": f"아는 부품이 아닙니다. 겹쳐 본 차이: {table}", "table": table}
    if len(order) > 1 and found[order[1]]["cost"] - found[order[0]]["cost"] < GAP_MIN:
        return {"why": f"어느 부품인지 뚜렷하지 않습니다. 겹쳐 본 차이: {table}", "table": table}
    if found[order[0]]["lead"] < TURN_GAP_MM:
        return {"why": f"{order[0]}인 것은 알겠지만 어느 쪽이 앞인지 뚜렷하지 않습니다. 앞을 알려 주는 곳(커넥터, 단자대)이 가려졌을 수 있습니다. 사진 가운데 쪽으로 옮기세요.", "table": table, "name": order[0], **found[order[0]]}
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
