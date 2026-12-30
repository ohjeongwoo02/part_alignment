"""세 손가락을 어느 방향, 어느 자리에서 대야 부품이 덜 밀리고 덜 돌아가는지 정한다. 로봇은 움직이지 않는다.

  jaw_choices   첫 턱을 둘 수 있는 각도(부품 방향 기준). 솟은 단자대 옆은 뺀다
  touch         한 각도에서 세 턱이 동시에 닿는 그리퍼 가운데와 점수
  search        각도를 훑어 점수가 가장 낮고 로봇이 갈 수 있는 것
- 팀원의 pick_unknown.py(2026-12-30 개선판, 커밋 f3ecf3e)를 옮긴 것이다. 점수의 식과 비중은 같다. 그쪽을 고쳐도 여기는 바뀌지 않는다
- 다르게 한 것: 그리퍼 치수는 gripper_io.py 값을 쓰고, 높이는 훑지 않고 화면에서 정한 손끝 높이만 본다
- 점은 부품에서 찍힌 N×3(사진 좌표 X, Y와 작업대에서 잰 높이, mm). tip은 손가락 끝 높이
- 접촉면 방향은 위에서 본 테두리로 어림한 것이다. 옆면을 직접 잰 값이 아니다
실행: python grip_touch.py    가상 부품으로 자체 점검
"""

import math
import time
from typing import NamedTuple

import numpy as np

SEARCH_SECONDS = 10.0  # 부품 하나의 자리를 찾는 시간 한도
SEARCH_POINTS = 2000  # 먼저 훑어볼 때 쓰는 점의 수
HOLD_MM = 4.0  # 손가락 끝에서 이만큼 위까지 부품이 있어야 닿은 것으로 본다


class Jaw(NamedTuple):
    width: float
    thick: float
    closed_d: float
    open_d: float


class Contact(NamedTuple):
    x: float
    y: float
    reach: float  # 가운데에서 턱까지
    cost: float  # 낮을수록 좋다


def object_axes(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(점들의 중심, 긴 쪽 방향, 긴 쪽 / 짧은 쪽, 크기 mm)."""
    values, vectors = np.linalg.eigh(np.cov(xyz[:, :2].T))
    long, short = math.sqrt(max(values[-1], 0)), math.sqrt(max(values[0], 1e-9))
    return xyz[:, :2].mean(0), vectors[:, -1], long / short, max(long, 1.0)


def jaw_choices(xyz: np.ndarray, mid: tuple[float, float], body: float, deg: float) -> list[int]:
    """첫 턱 각도 후보(부품 방향 기준, 0~119°)."""
    good = list(range(0, 120, 5))
    # 몸통보다 높이 솟은 것(단자대)이 가장자리에 있으면 그 옆에는 턱을 대지 않는다. 먼저 걸려 부품이 밀린다
    dx, dy = xyz[:, 0] - mid[0], xyz[:, 1] - mid[1]
    far = np.hypot(dx, dy)
    tall = (xyz[:, 2] > body + 4) & (far > 0.5 * np.percentile(far, 95))
    if tall.sum() > 100:
        bump = np.degrees(np.arctan2(dy[tall], dx[tall])) - deg
        away = {g: min(float(np.percentile(np.abs((bump - g - 120 * k + 180) % 360 - 180), 5)) for k in range(3)) for g in good}
        good = [g for g in good if away[g] > max(away.values()) - 12]
    return sorted({(g + fine) % 120 for g in good for fine in range(-2, 3)})


def _touch_from(p: np.ndarray, start: np.ndarray, tip: float, jaw0: float, jaw: Jaw, axes: tuple, rough: bool) -> Contact:
    """start에서 시작해 세 턱까지의 거리가 같아지는 자리를 찾고 점수를 낸다. 없으면 ValueError."""
    g, xy, dirs, rounds = np.array(start, float), p[:, :2], [np.array([math.cos(a), math.sin(a)]) for a in (math.radians(jaw0 + 120 * k) for k in range(3))], 10 if rough else 15
    for n in range(rounds):
        reach = []
        for u in dirs:
            along, across = (xy - g) @ u, (xy - g) @ (-u[1], u[0])
            lane = along[(np.abs(across) < jaw.width / 2) & (along > 0)]
            if lane.size < (8 if rough else 50):
                raise ValueError("턱이 닿을 옆면이 없습니다")
            reach.append(float(np.partition(lane, -8)[-8]))  # 튀는 점 몇 개는 건너뛴다
        mean = sum(reach) / 3
        step = sum((d - mean) * u for d, u in zip(reach, dirs)) * 2 / 3
        if np.hypot(*step) < 0.05:
            break
        if n < rounds - 1:
            g = g + 0.6 * step
    gap = max(reach) - min(reach)
    if gap > (2.0 if rough else 0.6):
        raise ValueError("세 턱이 동시에 닿는 자리를 찾지 못했습니다")
    if not jaw.closed_d / 2 + 1 < mean < jaw.open_d / 2 - 6:
        raise ValueError(f"턱이 지름 {mean * 2:.0f} mm에서 닿습니다. 그리퍼가 잡을 수 있는 크기({jaw.closed_d + 2:.0f}~{jaw.open_d - 12:.0f} mm)가 아닙니다")
    center, major, ratio, scale = axes
    widths, normals, contacts, errors = [], [], [], []
    for u, first in zip(dirs, reach):
        v = np.array([-u[1], u[0]])
        along, across = (xy - g) @ u, (xy - g) @ v
        if ((along > jaw.open_d / 2 - 3) & (along < jaw.open_d / 2 + jaw.thick + 3) & (np.abs(across) < jaw.width / 2 + 2)).any():
            raise ValueError("벌린 턱이 내려가다 부품에 닿습니다")
        patch = across[(np.abs(along - first) <= 2) & (np.abs(across) <= jaw.width / 2) & (p[:, 2] >= tip + HOLD_MM)]
        if patch.size == 0:
            raise ValueError("턱이 닿는 곳을 확인할 수 없습니다")
        widths.append(float(np.ptp(patch)))
        # 턱 폭을 7칸으로 나눠 칸마다 가장 바깥을 잇고, 그 기울기로 접촉면 방향을 어림한다
        edge = []
        for b in np.linspace(-jaw.width / 2, jaw.width / 2, 8)[:-1]:
            on = (across >= b) & (across < b + jaw.width / 7) & (np.abs(along - first) <= 5)
            if on.any():
                edge.append((float(np.median(across[on])), float(np.percentile(along[on], 90))))
        normal, unsure = -u, 0.5
        if len(edge) >= 3 and np.ptp(e := np.array(edge), axis=0)[0] > 1e-6:
            normal = -u + np.polyfit(e[:, 0], e[:, 1], 1)[0] * v
            normal, unsure = normal / np.linalg.norm(normal), 0.0
        normals.append(normal)
        contacts.append(g + first * u + float(np.median(patch)) * v)
        errors.append(1.0 - float(-u @ normal) + unsure)
    push, arm = np.array(normals), np.array(contacts) - center
    net, twist = push.sum(0), abs(float((arm[:, 0] * push[:, 1] - arm[:, 1] * push[:, 0]).sum()))
    # 면이 턱과 나란하지 않은 정도, 세 힘의 합(밀림), 긴 쪽으로 밀림, 도는 힘, 가운데에서 벗어남
    stability = 2 * np.mean(errors) + 2 * np.linalg.norm(net) + 2 * min(1.0, max(0.0, ratio - 1)) * abs(net @ major) + 2 * twist / scale + 1.5 * np.linalg.norm(g - center) / scale
    return Contact(float(g[0]), float(g[1]), mean, float(5 * gap + stability + 0.1 * (jaw.width - min(widths))))


def touch(xyz: np.ndarray, starts, tip: float, jaw0: float, jaw: Jaw, axes: tuple, rough: bool = False) -> Contact:
    """첫 턱이 jaw0°(사진 좌표)를 향할 때 가장 나은 자리. 시작하는 곳에 따라 다른 답이 나올 수 있어 starts(X, Y들)를 모두 본다. 없으면 ValueError."""
    p = xyz[xyz[:, 2] > tip]
    if rough and len(p) > SEARCH_POINTS:
        p = p[np.linspace(0, len(p) - 1, SEARCH_POINTS, dtype=int)]
    best, why = None, ValueError("잡을 자리가 없습니다")
    for start in starts:
        try:
            got = _touch_from(p, start, tip, jaw0, jaw, axes, rough)
        except ValueError as e:
            why = e
            continue
        if best is None or got.cost < best.cost:
            best = got
    if best is None:
        raise why
    return best


def search(xyz: np.ndarray, mid: tuple[float, float], tip: float, angles: list[float], jaw: Jaw, build):
    """점수가 가장 낮은 build(jaw0, contact)의 결과. build는 충돌과 경로를 보고, 안 되면 ValueError를 낸다. 하나도 없으면 ValueError.

    각도를 띄엄띄엄 훑고(점을 줄여서), 좋은 것 둘레를 자세히 본 뒤, 앞의 5개부터 모든 점으로 다시 확인한다."""
    until, axes = time.monotonic() + SEARCH_SECONDS, object_axes(xyz)
    _, major, ratio, scale = axes
    turn = lambda a, b: abs((a - b + 60) % 120 - 60)
    angles, long = sorted(angles), math.degrees(math.atan2(major[1], major[0]))
    first = [min(angles, key=lambda a: turn(a, long + side)) for side in (90, -90, 60, -60)] if ratio > 1.2 else []  # 길쭉하면 긴 옆면을 무는 방향부터
    coarse = list(dict.fromkeys(first + angles[::10]))
    shift, middle = min(16.0, max(2.0, scale * 0.5)), np.array(mid, float)
    starts = [middle] + [middle + sign * shift * axis for axis in (major, np.array([-major[1], major[0]])) for sign in (-1, 1)]
    best, why = None, ""

    def verify(todo: list) -> bool:
        nonlocal best, why
        done = False
        for angle, start in todo:
            if time.monotonic() > until:
                break
            try:
                got = touch(xyz, [start], tip, angle, jaw, axes)
                if best is None or got.cost < best[0]:  # 더 나쁜 자리는 경로를 볼 필요가 없다
                    best = got.cost, build(angle, got)
                done = True
            except ValueError as e:
                why = why or str(e)
        return done

    ranked = []

    def scan(some) -> None:
        for angle in some:
            if time.monotonic() > until:
                return
            try:
                ranked.append((touch(xyz, starts, tip, angle, jaw, axes, True), angle))
            except ValueError:
                pass

    scan(coarse)
    near = {a for _, angle in sorted(ranked, key=lambda q: q[0].cost)[:5] for a in angles if turn(a, angle) <= 2}
    scan(sorted(near - set(coarse)))
    ranked.sort(key=lambda q: q[0].cost)
    sampled = [(angle, (contact.x, contact.y)) for contact, angle in ranked]
    if not verify(sampled[:5]):
        # 상위 후보가 모두 막히면 이미 찾은 후보도 원본 점과 경로로 확인한다.
        verified = {angle for angle, _ in sampled[:5]}
        if not verify([(angle, middle) for angle in coarse if angle not in verified]):
            verify(sampled[5:])
    if best is None:
        raise ValueError(why or "시간 안에 잡을 자리를 찾지 못했습니다")
    return best[1]


def _test() -> None:
    from compare_angle import shape
    grid, jaw = np.stack([q.ravel() for q in np.meshgrid(np.arange(-40, 40, 0.4), np.arange(-40, 40, 0.4))]), Jaw(14, 8, 35, 120)
    for name, off_max in (("디스크", 2.0), ("고정자", 4.0), ("스텝모터", 12.0), ("경사블록", 14.0), ("박스", 12.0), ("육각기둥", 3.0)):
        h, aside = shape(name, *grid), []
        for deg in range(0, 360, 60):
            a = math.radians(deg + 7)
            xyz = np.c_[grid[0] * math.cos(a) - grid[1] * math.sin(a) + 300, grid[0] * math.sin(a) + grid[1] * math.cos(a) - 200, h][h > 8]
            body = float(xyz[:, 2].max() if name == "육각기둥" else np.median(xyz[:, 2]))
            tip = max(body / 2, 10)
            jaw0, c = search(xyz, (300, -200), tip, [deg + 7 + q for q in jaw_choices(xyz, (300, -200), body, deg + 7)], jaw, lambda *q: q)
            p = xyz[xyz[:, 2] > tip, :2] - (c.x, c.y)
            reach = [np.sort((p @ u)[np.abs(p @ (-u[1], u[0])) < 7])[-8] for u in (np.array([math.cos(b), math.sin(b)]) for b in np.radians([jaw0, jaw0 + 120, jaw0 + 240]))]
            aside.append(math.hypot(c.x - 300, c.y + 200))
            assert max(reach) - min(reach) <= 0.6 and aside[-1] <= off_max, (name, deg, reach, aside[-1], tip)
        print(f"통과: {name} 6방향, 부품 가운데에서 {min(aside):.1f}~{max(aside):.1f} mm 비켜 잡음")
    thin = np.c_[grid.T, np.where((np.abs(grid[0]) < 15) & (np.abs(grid[1]) < 15), 20.0, 0.0)]
    try:
        search(thin[thin[:, 2] > 8], (0, 0), 10.0, list(range(120)), jaw, lambda *q: q)
    except ValueError:
        print("통과: 30 mm 정사각형은 다 닫은 지름보다 작아 거부")
    else:
        raise AssertionError("가는 부품을 잡겠다고 했다")


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    _test()
