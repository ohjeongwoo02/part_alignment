"""부품 하나를 찍고 → 각도를 재고 → 틀어지지 않는 각도로 집고 → 옮기면서 돌리고 → 정해진 방향으로 벨트에 놓는다.

실행: python pick_align.py hub          연습. 아무것도 움직이지 않는다
      python pick_align.py hub real     실제 로봇
      python pick_align.py auto real    부품 이름을 적지 않는다. refs 폴더의 부품 가운데 무엇인지, 몇 도인지, 어디를 잡을지 스스로 정한다
                                        부품을 여러 개 놓아도 된다. 집기 쉬운 것부터 스스로 골라 하나씩 집는다
      python pick_align.py auto motor real
                                        여러 부품 가운데 모터만 집는다
      python pick_align.py unknown      미등록 부품을 깊이 형상으로 잡고 같은 방향으로 옮기는 연습
      python pick_align.py unknown real preset=N   N은 현물에 맞춰 설정한 그리퍼 파지 번호
      부품: hub(허브)  motor(스텝모터)  stator(스테이터)  eraser(지우개, 시험용)
      deg=30                            연습에서 부품을 놓는 각도
      check                             놓고 홈으로 온 뒤 다시 찍어 몇 도 틀어졌는지 재고 captures/angle_log.csv에 한 줄 더한다
                                        2°보다 틀어졌으면 다시 집어 맞춘다. 두 번까지
      over                              집지 않는다. 그리퍼 가운데를 부품 가운데 위 2 cm에 세워 얼마나 벗어나는지 눈으로 본다
      twice                             네모난 부품은 적지 않아도 이렇게 한다. 제자리에서 한 번 물었다 놓고 다시 찍은 뒤 집는다. 물면서 돌아간 각도까지 넣어 돌리므로 더 정확하고, 30초쯤 더 걸린다
      python pick_align.py stator real center
                                        가운데 맞추기. 둥근 부품을 제자리에서 물었다 놓으면 부품이 그리퍼 가운데로 온다. 다섯 자리에서 찍어 grip_fix.json을 고친다. 모든 부품에 쓴다
못 집어도 모르고 끝까지 움직이니 사람이 보고 있어야 한다.
이동 중에는 이 프로그램으로 멈출 수 없다. 펜던트 비상정지를 누른다.
"""

import csv
import dataclasses
import importlib
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import anypart
import sim
from part_angle import PARTS, CannotMeasure, Eye, heights, measure, turn_deg

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get("VISION_LAB_CODE", HERE.parents[1] / "code"))
if "VISION_LAB_CODE" not in os.environ and not (CODE / "D6" / "robot_io.py").is_file():
    team = HERE.parents[1] / "team-robot-lab" / "code"
    if (team / "D6" / "robot_io.py").is_file():
        CODE = team
    elif "real" in sys.argv[1:]:
        raise SystemExit("실제 장비에서 사용할 D3~D8 보정 폴더를 VISION_LAB_CODE로 지정하세요.")
    else:
        CODE = HERE.parents[1] / "vision-ai-robot-lab" / "code"
for day in ("D3", "D5", "D6", "D8"):
    sys.path.insert(0, str(CODE / day))
robot_io = importlib.import_module("robot_io")      # 이동과 안전 검사는 D6 파일을 그대로 쓴다
robot_view = importlib.import_module("robot_view")  # 관절값으로 팔 자세를 계산하는 D3 로봇 모델
gripper_io = importlib.import_module("gripper_io")  # 여닫기는 D8 파일을 그대로 쓴다

# ---------- 바꿔 쓰는 값 ----------
TARGET_DEG = {"hub": 0, "motor": 0, "stator": 0, "eraser": 0}  # 놓을 때 방향. 0이면 로봇 베이스 +X
PLACE_XY = (282.5, -10.0)                                      # 벨트에 놓을 자리 (로봇 좌표 mm)
GRIP_PRESET = {"stator": 5, "hub": 6, "motor": 7, "eraser": 3}  # JRT GUI에 저장한 파지 위치 번호 (1 컵, 2 인형, 4 다 오므림)
GRIPPER_DOS = (1, 0, 2, 3)  # 그리퍼 입력 1~4에 물린 로봇 DO 번호. 우리 로봇은 DO 0과 1이 서로 바뀌어 물려 있다(12/29 확인)
CLOSE_WAIT_S = {"eraser": 10.0}  # 닫기 신호 뒤 들기까지 기다리는 시간. 파지 3번(지우개)은 속도 10%라 오래 걸린다
CLOSE_WAIT_ELSE = 6.0
WAIT_PRESET = 1            # 다 벌리는 대기 위치 번호
OPEN_MM = 110.0            # 다 벌렸을 때 세 턱 안쪽 지름
TRAVEL_MM_S, NEAR_MM_S = 60.0, 40.0  # 옮길 때, 내리고 올릴 때 속도
SAFE_Z = 0.0               # 옮길 때 손가락 끝 높이 (로봇 좌표 mm)
# ---------- 잘 안 바꾸는 값 ----------
GRIP_DEPTH = {"eraser": 16.0, "motor": 20.0}  # 몸통 윗면에서 손가락 끝까지 내려가는 깊이. 모터는 10이면 위쪽만 물려 놓을 때 떨어졌다(12/30)
DEPTH_ELSE = 6.0           # 나머지 부품. 실제 장비에서 16은 약 1 cm 낮았다(12/29)
FINGER_ROOM = 26.0         # 다른 높이를 찾아볼 때 맨 위(축, 단자대)에서 이보다 깊이 내리지 않는다
FINGER_LONG = 42.0         # 어떤 때에도 맨 위에서 이보다 깊이 내리지 않는다. 손가락은 60 mm(code/D8의 JAW_LENGTH_MM)라 그리퍼 몸체까지 18 mm 남는다
PLACE_GAP = 1.0            # 벨트에서 이만큼 위에서 놓는다
JAW0_DEG = 59.3            # 첫 턱이 도구 X축에서 돌아간 각도. 조가 잰 값은 59(code/D7/2_move_path.py), 12/29 실제로 문 결과 세 번으로는 59.3
WRIST_DEG = (-150.0, 150.0)
JAW_W, JAW_T, CLOSED_MM = 14.0, 8.0, 35.0
FINGER_MM = 296.0          # 플랜지~손가락 끝 길이. 12/29 실제 장비에서 벌린 손끝이 작업대에 거의 닿은 자리로 계산했다 (길어야 296)
OVER_MM = 20.0             # over에서 부품 맨 위와 손가락 끝 사이
FIX_OVER_DEG = 2.0         # check에서 이보다 틀어졌으면 놓은 자리에서 다시 집어 맞춘다
FIX_MAX = 2                # 다시 맞추는 최대 횟수
CENTER_N = 5
CENTER_WHERE = ("사진 가운데", "사진 왼쪽 위", "사진 왼쪽 아래", "사진 오른쪽 아래", "사진 오른쪽 위")  # 첫 자리는 가운데
TURN_DEG_S = 30.0          # 직선 이동 중 가장 빨리 도는 관절의 속도 상한. 넘으면 이동을 늦춘다
BEND_DEG = 10.0            # 팔꿈치나 손목이 곧게 펴진 자세에서 이만큼은 떨어져 있어야 한다
SIM_KIND = {"hub": "oldham_disc", "motor": "motor", "stator": "tmed_stator", "eraser": "eraser"}


class Stop(Exception):
    """더 가면 안 된다. 이유를 보여 주고 멈춘다."""


# ===== 1. 촬영 =====

def open_camera():
    before = Path.cwd()
    os.chdir(CODE / "D5")  # D5 파일이 captures/camera.json을 이 폴더에서 찾는다
    try:
        scene = importlib.import_module("1_capture_scene")
        return scene, scene.connect_saved()
    except ModuleNotFoundError as e:
        raise SystemExit(f"카메라 SDK가 없습니다({e.name}). 카메라를 쓰는 노트북에서 실행하세요.") from None
    finally:
        os.chdir(before)


# ===== 2. 각도 계산 =====

def capture_clearance(eye, depth, thing):
    """집을 곳 주위 2 mm 격자에 관측 수와 대상 밖 최고 Z를 기록한다."""
    x, y, z = eye.to_base(depth)
    cx, cy = thing["x"], thing["y"]
    near = (np.abs(x - cx) < 120) & (np.abs(y - cy) < 120)
    col = np.floor((x[near] - cx) / 2 + 60).astype(int)
    row = np.floor((y[near] - cy) / 2 + 60).astype(int)
    seen = np.zeros((120, 120), int)
    other = np.full(seen.shape, -np.inf)
    target = np.zeros(depth.shape, bool)
    target[thing["at"]] = True
    outside = ~target[near]
    np.add.at(seen, (row, col), 1)
    np.maximum.at(other, (row[outside], col[outside]), z[near][outside])
    return cx, cy, seen, other


def look(eye: Eye, name: str, depth: np.ndarray, offset: tuple[float, float], refs: dict | None = None, need_place: bool = True) -> dict:
    """공급 자리의 부품 하나를 잰다. 놓을 자리는 비어 있어야 한다."""
    things = eye.find(depth)
    spot = PLACE_XY[0] - offset[0], PLACE_XY[1] - offset[1]
    room = OPEN_MM / 2 + JAW_T + 5
    if need_place and any(np.hypot(t["px"] - spot[0], t["py"] - spot[1]).min() < room for t in things):
        raise Stop("벨트에 놓을 자리가 비어 있지 않습니다. 치우고 다시 하세요.")
    if len(things) != 1:
        raise Stop(f"물건이 {len(things)}개 보입니다. 공급 자리에 부품 하나만 두세요.")
    things[0]["clearance"] = capture_clearance(eye, depth, things[0])
    if name == "unknown":
        thing = things[0]
        if thing["edge"]:
            raise Stop("부품 전체가 보이지 않습니다.")
        h = thing["h"]
        if not np.all(np.isfinite(h)) or not np.any(h > 5):
            raise Stop("파지 높이를 계산할 유효한 깊이가 부족합니다.")
        body, top = heights(h)
        if not np.isfinite([body, top]).all() or body < 9:
            raise Stop("바닥 여유와 접촉 깊이를 확보할 수 없습니다.")
        return dict(thing=thing, name=name, x=thing["x"], y=thing["y"],
                    body=body, top=top, deg=0.0)
    return look_auto(eye, things[0], refs) if refs else {**measure(name, things[0]), "thing": things[0]}


def points(things: list[dict], me: dict) -> np.ndarray:
    """집을 부품이 아닌 다른 물건들의 점 (x, y, 높이). 턱이 내려갈 자리에 있는지 본다."""
    rest = [np.c_[t["px"], t["py"], t["h"]] for t in things if t is not me]
    return np.vstack(rest) if rest else np.empty((0, 3))


def look_many(eye: Eye, depth: np.ndarray, offset: tuple[float, float], refs: dict, want: str | None = None, near: tuple | None = None) -> tuple[list[dict], list[str]]:
    """사진 속 부품을 모두 알아본다. (집을 수 있는 후보들, 못 쓰는 것의 이유). want면 그 부품만, near면 그 자리에 가장 가까운 것 하나만."""
    things = eye.find(depth)
    spot = PLACE_XY[0] - offset[0], PLACE_XY[1] - offset[1]
    if any(np.hypot(t["px"] - spot[0], t["py"] - spot[1]).min() < OPEN_MM / 2 + JAW_T + 5 for t in things):
        raise Stop("벨트에 놓을 자리가 비어 있지 않습니다. 치우고 다시 하세요.")
    look_at = things
    if near is not None:
        look_at = sorted(things, key=lambda t: math.dist((t["x"], t["y"]), near))[:1]
        if not look_at or math.dist((look_at[0]["x"], look_at[0]["y"]), near) > 25:
            raise Stop("한 번 물었던 부품이 그 자리에 없습니다.")
    parts, why = [], []
    for t in look_at:
        try:
            t["clearance"] = capture_clearance(eye, depth, t)
            part = {**look_auto(eye, t, refs), "others": points(things, t)}
        except (Stop, CannotMeasure) as e:
            why.append(f"X {t['x']:.0f} Y {t['y']:.0f}: {e}")
            continue
        if want is None or part["name"] == want:
            parts.append(part)
    return parts, why


def choose(eye: Eye, limits, shot: tuple, parts: list[dict], why: list[str], offset: tuple[float, float]) -> tuple[dict, dict]:
    """후보마다 집는 계획을 세워 점수가 가장 낮은 것을 스스로 고른다. 세 턱이 고르게 닿고 손목을 덜 돌리는 것이 먼저다. 사람에게 묻지 않는다."""
    ready = []
    for part in parts:
        try:
            ready.append((part, plan(eye, limits, part, offset)))
        except Stop as e:
            why.append(f"{PARTS[part['name']][0]} (X {part['x']:.0f} Y {part['y']:.0f}): {e}")
    for w in why:
        print("  집을 수 없음:", w)
    if not ready:
        raise Stop("집을 수 있는 부품이 없습니다. " + (why[0] if why else "부품이 안 보입니다."))
    ready.sort(key=lambda q: q[1]["score"])
    if len(ready) == 1:
        return ready[0]
    out = shot[0].copy()
    print(f"\n집을 수 있는 부품이 {len(ready)}개 있습니다")
    for n, (part, job) in enumerate(ready, 1):
        print(f"  {n}번 {PARTS[part['name']][0]}: X {part['x']:.0f} Y {part['y']:.0f}, {part['deg']:.0f}°" + ("  ← 이것부터 집습니다" if n == 1 else ""))
        at = eye.to_pixel(part["x"], part["y"], eye.table_z(part["x"], part["y"]) + part["body"])
        cv2.circle(out, at, 34, (40, 40, 230), -1, cv2.LINE_AA)
        cv2.putText(out, str(n), (at[0] - 17, at[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (255, 255, 255), 5, cv2.LINE_AA)
    path = HERE / "captures" / "choose.png"
    path.parent.mkdir(exist_ok=True)
    cv2.imencode(".png", out)[1].tofile(path)
    print(f"  번호를 적은 사진: {path}")
    return ready[0]


def look_auto(eye: Eye, thing: dict, refs: dict) -> dict:
    """이름을 모르는 부품을 알아보고 잰다. 규칙을 따로 만들어 둔 부품이면 그 방법으로도 재서 서로 맞는지 본다."""
    if thing["edge"]:
        raise Stop("부품이 사진 끝이나 그리퍼 가까이에 있어 다 안 보입니다. 가운데로 옮기세요.")
    got = anypart.recognize(thing, refs)
    if got["why"]:
        raise Stop(got["why"])
    name = got["name"]
    PARTS.setdefault(name, (name, float(refs[name]["period"])))
    TARGET_DEG.setdefault(name, 0.0)
    GRIP_PRESET[name] = refs[name]["preset"]
    body, top = heights(thing["h"])
    part = {"name": name, "x": got["x"], "y": got["y"], "deg": turn_deg(0.0, got["deg"], PARTS[name][1]), "body": body, "top": top, "thing": thing, "auto": True, "table": got["table"]}
    try:
        other = turn_deg(part["deg"], measure(name, thing)["deg"], PARTS[name][1])
    except (KeyError, CannotMeasure):
        return part  # 따로 만든 규칙이 없거나 그 규칙으로는 못 쟀다
    if abs(other) > 5:
        raise Stop(f"두 가지 방법으로 잰 각도가 {abs(other):.0f}° 다릅니다. 부품이 바로 놓였는지 보세요.")
    return part


# ===== 3. 최적 파지각 =====

def jaw_choices(part: dict, tip_up: float) -> list[float]:
    """부품 방향에서 첫 턱까지의 각도 가운데 부품이 틀어지지 않는 것들. 세 턱은 120°마다 있다."""
    name = part["name"]
    if name == "unknown":
        # 세 턱은 120도 대칭이다. plan_at의 세부 탐색과 합치면 1도 간격이다.
        good = list(range(0, 120, 5))
    elif part.get("auto"):
        edge = anypart.outline(part["thing"]["px"], part["thing"]["py"], part["thing"]["h"], tip_up)
        good = anypart.steady_jaws(edge, part["deg"], JAW_W) if len(edge) else []
        if not good:
            raise Stop("세 턱으로 잡을 수 있는 각도가 없습니다. 크기나 모양이 이 그리퍼에 맞지 않습니다.")
    elif name == "hub":       # 홈의 두 끝에서 세 턱이 모두 가장 멀다(30°)
        good = [30, 90]
    elif name == "eraser":  # 턱 하나는 짧은 옆면, 둘은 긴 옆면. 긴 옆면에 하나를 대면 나머지 둘이 모서리를 눌러 17° 돌아갔다(12/29)
        good = [0, 180]
    elif name == "motor":   # 턱 하나는 평평한 옆면, 둘은 반대쪽 모서리. 커넥터가 높으면 커넥터 반대쪽만 쓴다
        good = [180, 90, 0, -90] if part["side_h"] < tip_up - 2 else [180]
    else:                   # 스테이터는 둥글어 어느 각도나 같다
        good = list(range(0, 120, 5))
    # 몸통보다 높이 솟은 것(단자대)이 가장자리에 있으면 그 옆에는 턱을 대지 않는다. 먼저 걸려 부품이 밀린다
    t = part["thing"]
    dx, dy = t["px"] - part["x"], t["py"] - part["y"]
    far = np.hypot(dx, dy)
    tall = (t["h"] > part["body"] + 4) & (far > 0.5 * np.percentile(far, 95))
    if tall.sum() > 100:
        bump = np.degrees(np.arctan2(dy[tall], dx[tall])) - part["deg"]
        away = {g: min(float(np.percentile(np.abs((bump - g - 120 * k + 180) % 360 - 180), 5)) for k in range(3)) for g in good}
        good = [g for g in good if away[g] > max(away.values()) - 12]
    return [g + 120 * k for g in good for k in range(3)]


def touch(part: dict, tip_up: float, jaw0: float) -> tuple[tuple[float, float], float, float, float]:
    """세 턱이 동시에 닿는 그리퍼 가운데와, 그때 가운데에서 턱까지 거리, 세 거리의 차이(최대 - 최소).

    세 턱은 같은 속도로 오므라든다. 먼저 닿는 턱이 있으면 부품이 밀리거나 돈다. 그래서 거리가 셋 다 같아지는 자리를 찾는다.
    """
    t = part["thing"]
    on = t["h"] > tip_up
    x, y = t["px"][on], t["py"][on]
    g = np.array([part["x"], part["y"]])
    dirs = [np.array([math.cos(a), math.sin(a)]) for a in (math.radians(jaw0 + 120 * k) for k in range(3))]
    for _ in range(30):
        reach = []
        for u in dirs:
            along, across = (x - g[0]) * u[0] + (y - g[1]) * u[1], (y - g[1]) * u[0] - (x - g[0]) * u[1]
            lane = along[(np.abs(across) < JAW_W / 2) & (along > 0)]
            if lane.size < 50:
                raise Stop("턱이 닿을 옆면이 없습니다.")
            reach.append(float(np.partition(lane, -8)[-8]))
        mean = sum(reach) / 3
        step = sum((d - mean) * u for d, u in zip(reach, dirs)) * 2 / 3
        g = g + 0.6 * step
        if np.hypot(*step) < 0.05:
            break
    if max(reach) - min(reach) > 0.6:
        raise Stop("세 턱이 동시에 닿는 자리를 찾지 못했습니다.")
    if not CLOSED_MM / 2 + 1 < mean < OPEN_MM / 2 - 6:
        raise Stop(f"턱이 {mean * 2:.0f} mm에서 닿습니다. 그리퍼가 잡을 수 있는 크기가 아닙니다.")
    for u in dirs:  # 다 벌린 턱이 내려가는 길
        along, across = (x - g[0]) * u[0] + (y - g[1]) * u[1], (y - g[1]) * u[0] - (x - g[0]) * u[1]
        if ((along > OPEN_MM / 2 - 3) & (np.abs(across) < JAW_W / 2 + 2)).any():
            raise Stop("벌린 턱이 내려가다 부품에 닿습니다.")
    widths = []
    cx, cy, seen, other = t["clearance"]
    for u, first in zip(dirs, reach):
        along = (x - g[0]) * u[0] + (y - g[1]) * u[1]
        across = (y - g[1]) * u[0] - (x - g[0]) * u[1]
        patch = across[(np.abs(along - first) <= 2) & (np.abs(across) <= JAW_W / 2)
                       & (t["h"][on] >= tip_up + 4)]
        width = float(np.ptp(patch)) if len(patch) else 0.0
        if width < 4:
            raise Stop("턱에 닿는 면의 폭이 4 mm 미만입니다.")
        widths.append(width)
        # 칸 중심에 반대각선만큼 여유를 둬 턱의 경계에 걸친 칸도 검사한다.
        margin = math.sqrt(2)
        row, col = np.ogrid[:seen.shape[0], :seen.shape[1]]
        dx = cx + (col - 59.5) * 2 - g[0]
        dy = cy + (row - 59.5) * 2 - g[1]
        end = OPEN_MM / 2 + JAW_T
        if max(abs(g[0] - cx), abs(g[1] - cy)) + math.hypot(end, JAW_W / 2) >= 120:
            raise Stop("손가락 경로가 관측 지도 밖입니다.")
        d = dx * u[0] + dy * u[1]
        swept = (d >= first - 2 - margin) & (d <= end + margin) & (np.abs(dy * u[0] - dx * u[1]) <= JAW_W / 2 + margin)
        if np.any(seen[swept] < 3) or np.any(other[swept] >= part["tip_base_z"]):
            raise Stop("손가락 경로에 미측정 영역 또는 다른 물체가 있습니다.")
    return (float(g[0]), float(g[1])), mean, max(reach) - min(reach), min(widths)


def blocked(others: np.ndarray, grip: tuple[float, float], jaw0: float, radius: float, tip_up: float) -> bool:
    """벌린 턱이 내려가 닫히는 길에 다른 물건이 있는가. 자리 오차를 생각해 둘레를 5 mm 넓게 본다."""
    tall = others[others[:, 2] > tip_up - 5]
    dx, dy = tall[:, 0] - grip[0], tall[:, 1] - grip[1]
    for k in range(3):
        a = math.radians(jaw0 + 120 * k)
        along, across = dx * math.cos(a) + dy * math.sin(a), dy * math.cos(a) - dx * math.sin(a)
        if ((along > radius - 5) & (along < OPEN_MM / 2 + JAW_T + 5) & (np.abs(across) < JAW_W / 2 + 5)).any():
            return True
    return False


# ===== 4. 경로 =====

GRIP_SHIFT = [0.0, 0.0]  # 손목 회전축에서 그리퍼 가운데까지 치우친 양(mm). 손목이 0°일 때의 X, Y. grip_fix.json에서 읽는다


def aim(xy: tuple[float, float], rz: float) -> tuple[float, float]:
    """그리퍼 가운데가 xy에 오게 하려면 로봇에 보낼 자리. 그리퍼가 축에서 치우쳐 있어 손목 각도마다 다르다."""
    c, s = math.cos(math.radians(rz)), math.sin(math.radians(rz))
    return xy[0] - c * GRIP_SHIFT[0] + s * GRIP_SHIFT[1], xy[1] - s * GRIP_SHIFT[0] - c * GRIP_SHIFT[1]


def plan(eye: Eye, limits, part: dict, offset: tuple[float, float], keep_rz: float | None = None) -> dict:
    """손끝 높이를 바꿔 가며 계획을 세우고 점수가 가장 낮은 것을 고른다. 모든 높이가 안 되면 Stop.

    점수 = 세 턱이 닿는 거리의 차이(mm) + 손목이 도는 각도 × 0.02 + 평소 깊이에서 벗어난 mm × 0.1.
    위가 좁고 아래가 넓은 부품은 평소 깊이에서 못 잡아도 더 깊은 곳에서 잡을 수 있다. keep_rz를 주면 그 손목 각도를 그대로 쓴다.
    """
    low, usual = max(part["top"] - FINGER_ROOM, 4.0), part["body"] - GRIP_DEPTH.get(part["name"], DEPTH_ELSE)
    usual = max(usual, float(np.percentile(part["thing"]["h"], 99.9)) - FINGER_LONG, 4.0)  # 가는 축은 점이 적어 top에 안 잡힐 때가 있다
    heights_mm = [usual] + [h for h in np.arange(low, part["body"] - 4.9, 3.0) if abs(h - usual) > 1.5]
    best, why = None, None
    for tip_up in heights_mm:
        try:
            job = plan_at(eye, limits, part, offset, float(tip_up), keep_rz)
        except Stop as e:
            why = why or e
            continue
        job["score"] = job["contact_score"] + 0.1 * abs(tip_up - usual)
        if best is None or job["score"] < best["score"]:
            best = job
    if best is None:
        raise why
    return best


def plan_at(eye: Eye, limits, part: dict, offset: tuple[float, float], tip_up: float, keep_rz: float | None) -> dict:
    """손끝 높이 하나에서 집는 자세, 놓는 자세와 경유점. 하나라도 위험하면 Stop. 로봇은 움직이지 않는다."""
    turn = 0.0 if part["name"] == "unknown" else turn_deg(part["deg"], TARGET_DEG[part["name"]], PARTS[part["name"]][1])  # 짧은 쪽으로 돈다. +는 반시계
    if part["body"] - tip_up < 5:
        raise Stop(f"몸통 높이 {part['body']:.0f} mm, 맨 위 {part['top']:.0f} mm라 5 mm 이상 깊게 잡을 수 없습니다.")
    rx, ry, _ = limits.tool_rotation_deg
    home_rz = limits.home_pose.rotation_deg[2]

    angles = jaw_choices(part, tip_up)
    wrists = {round(home_rz + turn_deg(home_rz, part["deg"] + j + fine - JAW0_DEG + turn / 2) - turn / 2, 6)
              for j in angles for fine in (-2, -1, 0, 1, 2)}
    best = None
    reason = "손목 회전 범위 안에 후보가 없습니다."
    contacts = {}
    floor_z = eye.table_z(part["x"], part["y"])
    part_at_height = dict(part, tip_base_z=floor_z + tip_up)
    for wrist in sorted(wrists if keep_rz is None else [keep_rz]):
        end = wrist + turn
        if not all(WRIST_DEG[0] <= angle <= WRIST_DEG[1] for angle in (wrist, end)):
            continue
        angle = round((wrist + JAW0_DEG) % 120, 6)
        if angle not in contacts:
            try:
                contacts[angle] = touch(part_at_height, tip_up, angle)
            except Stop as exc:
                reason = str(exc)
                contacts[angle] = None
        contact = contacts[angle]
        if contact is None:
            continue
        center, radius, gap, width = contact
        if len(part.get("others", ())) and blocked(part["others"], center, angle, radius, tip_up):
            reason = "옆 부품에 손가락이 닿습니다."
            continue
        score = gap + 0.02 * (abs(wrist - home_rz) + abs(end - home_rz)) + 0.05 * (JAW_W - width)
        if best is None or score < best[0]:
            best = score, wrist, end, center, radius, gap, width
    if best is None:
        raise Stop(reason)
    score, rz_pick, rz_place, (gx, gy), radius, gap, width = best
    # 비켜 잡은 만큼 놓을 때도 비켜야 부품 가운데가 놓을 자리에 온다. 부품과 함께 turn만큼 돈다
    dx, dy, a = gx - part["x"], gy - part["y"], math.radians(turn)
    place = PLACE_XY[0] + dx * math.cos(a) - dy * math.sin(a), PLACE_XY[1] + dx * math.sin(a) + dy * math.cos(a)
    pick, place = aim((gx + offset[0], gy + offset[1]), rz_pick), aim(place, rz_place)
    z_pick = eye.table_z(part["x"], part["y"]) + tip_up
    z_place = eye.table_z(PLACE_XY[0] - offset[0], PLACE_XY[1] - offset[1]) + tip_up + PLACE_GAP
    if SAFE_Z < max(z_pick, z_place) + 30:
        raise Stop(f"SAFE_Z가 낮습니다. {max(z_pick, z_place) + 30:.0f} 이상으로 올리세요.")

    def at(xy, z, rz):
        return robot_io.Pose(xy[0], xy[1], z, (rx, ry, rz))

    steps = [("부품 위로", at(pick, SAFE_Z, rz_pick), TRAVEL_MM_S), ("집으러 내려가기", at(pick, z_pick, rz_pick), NEAR_MM_S), ("닫기", None, 0),
             ("들기", at(pick, SAFE_Z, rz_pick), NEAR_MM_S), ("돌리면서 옮기기", at(place, SAFE_Z, rz_place), TRAVEL_MM_S),
             ("놓으러 내려가기", at(place, z_place, rz_place), NEAR_MM_S), ("열기", None, 0), ("올라오기", at(place, SAFE_Z, rz_place), NEAR_MM_S)]
    if abs(turn) > 90:  # 한 번에 180° 가까이 돌면 로봇이 반대로 돌 수 있다. 가운데에서 한 번 나눈다
        middle = at(((pick[0] + place[0]) / 2, (pick[1] + place[1]) / 2), SAFE_Z, (rz_pick + rz_place) / 2)
        steps.insert(4, ("돌리면서 옮기기 (절반)", middle, TRAVEL_MM_S))
    steps = [(label, pose, min(speed, limits.speed_max_mm_s)) for label, pose, speed in steps]
    for name, pose, speed in steps:
        if pose is not None:
            try:
                robot_io.check_pose(limits, pose, speed)
            except robot_io.SafetyError as e:
                raise Stop(f"{name}: {e}") from None
    return {"steps": steps, "contact_score": score, "width": width, "turn": turn, "rz": (rz_pick, rz_place), "grip": (gx, gy), "radius": radius, "gap": gap, "tip_up": tip_up,
            "above": SAFE_Z - z_pick + tip_up - part["top"]}


def plan_over(eye: Eye, part: dict, job: dict, offset: tuple[float, float]) -> list:
    """부품 가운데 위 OVER_MM에 그리퍼 가운데를 세우는 경유점. 여닫지 않는다."""
    x, y = aim((part["x"] + offset[0], part["y"] + offset[1]), job["rz"][0])
    low = dataclasses.replace(job["steps"][0][1], x_mm=x, y_mm=y, z_mm=eye.table_z(part["x"], part["y"]) + part["top"] + OVER_MM)
    high = dataclasses.replace(low, z_mm=SAFE_Z)
    return [("부품 가운데 위로", high, TRAVEL_MM_S), ("2 cm 위까지 내려가기", low, NEAR_MM_S), ("올라오기", high, NEAR_MM_S)]


def plan_center(job: dict) -> list:
    """제자리에서 물었다 놓는 경유점. 옮기지 않는다."""
    s = job["steps"]
    return [s[0], s[1], ("닫기", None, 0), ("열기", None, 0), ("올라오기", s[0][1], NEAR_MM_S)]


def fit_center(rows: list[dict], old: dict | None) -> dict:
    """그리퍼를 보낸 자리와, 물린 뒤 사진에서 본 부품 가운데를 맞대 새 보정값을 구한다.

    사진 자리 = R(turn)(보낸 자리 + R(손목) 치우침) + 옮김. 치우침은 그리퍼가 손목 회전축에서 벗어난 양이라 손목 각도가 여러 가지여야 구할 수 있다.
    한 자리씩 빼고도 구해, 그 자리를 얼마나 맞히는지로 믿을 만한지 본다.
    """
    def solve(use: list[dict]) -> tuple[float, float, np.ndarray]:
        best = None
        for turn in np.arange(-6, 6.001, 0.02):
            left, right = [], []
            for q in use:
                a, b = math.radians(turn), math.radians(turn + q["rz"])
                left += [[1, 0, math.cos(b), -math.sin(b)], [0, 1, math.sin(b), math.cos(b)]]
                right += [q["seen_x"] - math.cos(a) * q["x"] + math.sin(a) * q["y"], q["seen_y"] - math.sin(a) * q["x"] - math.cos(a) * q["y"]]
            left, right = np.array(left), np.array(right)
            got = np.linalg.lstsq(left, right, rcond=None)[0]
            miss = float(((left @ got - right) ** 2).sum())
            if best is None or miss < best[0]:
                best = miss, float(turn), got
        return best

    def off(q: dict, turn: float, got: np.ndarray) -> float:
        a, b = math.radians(turn), math.radians(turn + q["rz"])
        x = math.cos(a) * q["x"] - math.sin(a) * q["y"] + got[0] + math.cos(b) * got[2] - math.sin(b) * got[3]
        y = math.sin(a) * q["x"] + math.cos(a) * q["y"] + got[1] + math.sin(b) * got[2] + math.cos(b) * got[3]
        return math.hypot(x - q["seen_x"], y - q["seen_y"])

    _, turn, got = solve(rows)
    alone = [off(q, *solve([p for p in rows if p is not q])[1:]) for q in rows]
    first = math.radians(old["turn_deg"]) if old else 0.0  # 이미 쓰던 보정 위에 이번에 잰 것을 더한다
    x = math.cos(first) * got[0] - math.sin(first) * got[1] + (old["x"] if old else 0.0)
    y = math.sin(first) * got[0] + math.cos(first) * got[1] + (old["y"] if old else 0.0)
    return {"turn_deg": round(math.degrees(first) + turn, 2), "x": round(float(x), 2), "y": round(float(y), 2), "shift": [round(float(got[2]), 2), round(float(got[3]), 2)],
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "left_mm": round(float(np.mean([off(q, turn, got) for q in rows])), 2), "check_mm": round(max(alone), 2), "rows": rows}


# ===== 5. 움직이기 =====

def match_tcp(robot, limits, finger_mm: float):
    """펜던트 TCP 길이를 알아내, 그리퍼 길이를 두 번 더하지 않게 맞춘 limits와 그 TCP 길이를 돌려준다.

    로봇이 알려 주고 받는 위치는 펜던트 TCP 자리다. 관절값으로 계산한 플랜지에서 그 자리까지가 TCP 길이다.
    우리가 더할 길이 = 진짜 그리퍼 길이 - 펜던트 TCP 길이. 길이가 296이고 TCP가 177이면 119를 더한다.
    """
    joints, now = robot.joints_deg(), robot.tool_pose()
    flange, told = robot_view.link_frames(robot_view.load_dh(), joints)[6], robot_view.pose_matrix(robot_view.pose6(now))
    x, y, tcp = flange[:3, :3].T @ (told[:3, 3] - flange[:3, 3])
    turned = math.degrees(np.linalg.norm(robot_view.turn_vector(told[:3, :3] @ flange[:3, :3].T)))
    if math.hypot(x, y) > 3 or turned > 1 or not -1 < tcp < 300:
        raise Stop(f"관절값과 로봇이 알려 주는 위치가 맞지 않습니다 (옆 {math.hypot(x, y):.0f} mm, 길이 {tcp:.0f} mm, 방향 {turned:.1f}°). 펜던트 TCP의 X, Y, 방향이 0인지 보고 강사님께 물어보세요.")
    return dataclasses.replace(limits, tool_offset_mm=finger_mm - float(tcp), home_pose=now), float(tcp)


def check_arm(limits, joints, steps: list, finger_mm: float) -> list:
    """팔이 홈에서 모든 경유점을 곧게 지나갈 수 있는지 로봇 모델로 본다. 관절이 너무 빨리 돌면 그 이동을 늦춘다."""
    dh, out = robot_view.load_dh(), []
    back = np.eye(4)
    back[2, 3] = -finger_mm
    for name, pose, speed in steps:
        if pose is not None:
            target = robot_view.pose_matrix(robot_view.pose6(pose)) @ back
            start = robot_view.link_frames(dh, joints)[6]
            path, reached = robot_view.linear_steps(dh, joints, target)
            if not reached or min(min(robot_view.singular_margin(q)) for q in path[1:] or path) < BEND_DEG:
                raise Stop(f"{name}: 팔이 곧게 가지 못하는 자리입니다. 부품을 로봇에 더 가까이 놓으세요.")
            rate = robot_view.turn_per_mm(path, float(np.linalg.norm(target[:3, 3] - start[:3, 3]))) * speed
            speed, joints = (speed * TURN_DEG_S / rate if rate > TURN_DEG_S else speed), path[-1]
        out.append((name, pose, speed))
    return out


robot_io.HOME_SPEED_DEG_S, robot_io.HOME_ACCEL_DEG_S2 = 10.0, 20.0  # 홈으로 돌아가는 관절 속도(°/s)와 가속도. D6의 5, 10에서 올렸다
NOW = {"name": ""}  # 지금 다루는 부품


def run(robot, limits, gripper, steps: list, real: bool, ask, world=None, ask_at: int = 1) -> bool:
    """끝까지 하면 True. 사람이 높이나 턱 방향이 다르다고 하면 내려가지 않고 False."""
    holding, tip = False, None
    try:
        for i, (name, pose, speed) in enumerate(steps, 1):
            print(f"  {i}. {name}")
            if pose is not None:
                robot_io.move_to(robot, limits, pose, speed)
                tip = pose
                if i == ask_at and ask and not ask():
                    return False
                continue
            close = name == "닫기"
            holding = True  # 신호를 보내다 멈춰도 잡고 있다고 본다
            (gripper.grip if close else gripper.release)()
            if real:
                time.sleep(CLOSE_WAIT_S.get(NOW["name"], CLOSE_WAIT_ELSE) if close else gripper_io.GRIP_WAIT_S + 1)
                if not close:  # 열기 신호를 놓친 적이 있다(12/29). 한 번 더 껐다 켠다. 이미 열렸으면 움직이지 않는다
                    gripper._now = [None] * len(gripper._dos)
                    gripper.release()
                    time.sleep(gripper_io.GRIP_WAIT_S)
            else:
                (world.grip if close else world.release)(tip)
            holding = close
        return True
    except (robot_io.SafetyError, KeyboardInterrupt) as e:
        more = " 그리퍼가 부품을 잡고 있을 수 있습니다. 펜던트로 내린 뒤 여세요." if holding else ""
        raise Stop(f"움직이다 멈췄습니다: {e}.{more}") from None


# ===== 6. 확인 (check) =====

def check_placed(eye: Eye, name: str, depth: np.ndarray, offset: tuple[float, float], refs: dict | None = None) -> dict:
    """놓은 자리의 부품을 다시 재서 목표와 몇 도, 몇 mm 다른지. 못 재면 이유만 돌려준다."""
    spot = PLACE_XY[0] - offset[0], PLACE_XY[1] - offset[1]
    try:
        things = eye.find(depth)
        near = [t for t in things if math.dist((t["x"], t["y"]), spot) < 50]
        if len(near) != 1:
            return {"why": "놓을 자리에서 부품을 찾지 못함"}
        near[0]["clearance"] = capture_clearance(eye, depth, near[0])
        part = look_auto(eye, near[0], refs) if refs else measure(name, near[0])
        if part["name"] != name:
            return {"why": f"놓은 뒤에는 {part['name']}(으)로 보임"}
    except (CannotMeasure, Stop) as e:
        return {"why": str(e)}
    return {"deg": part["deg"], "error": round(turn_deg(TARGET_DEG[name], part["deg"], PARTS[name][1]), 2),
            "mm": round(math.dist((part["x"], part["y"]), spot), 1), "why": "", "part": {**part, "thing": near[0], "others": points(things, near[0])}}


def is_round(part: dict) -> bool:
    """위에서 본 모양이 둥근가. 둥글지 않으면 물 때 모서리가 걸려 돌아가기 쉽다."""
    edge = anypart.outline(part["thing"]["px"], part["thing"]["py"], part["thing"]["h"], max(part["body"] - 10, 4))
    if not len(edge):
        return False
    hull = cv2.convexHull(edge.astype(np.float32))
    return cv2.contourArea(hull) > 0.88 * math.pi * cv2.minEnclosingCircle(hull)[1] ** 2


def save_turn(name: str, real: bool, before: float, job: dict, found: dict, attempt: int) -> None:
    """손목을 얼마나, 어디까지 돌렸을 때 몇 도 틀어졌는지. 많이 돌린 것이 더 틀어지는지 보는 자료다."""
    path = HERE / "captures" / "turn_log.csv"
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["시각", "장비", "부품", "다시 맞춘 횟수", "놓기 전 각도", "돌린 각도", "집을 때 손목", "놓을 때 손목", "오차"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "실제" if real else "연습", name, attempt, round(before, 2), round(job["turn"], 1), round(job["rz"][0], 1), round(job["rz"][1], 1), found.get("error", "")])


def save_squeeze(name: str, real: bool, before: dict, after: dict, job: dict) -> None:
    """제자리에서 한 번 물었을 때 부품이 얼마나 밀리고 돌았는지. 파지 방법을 비교하는 자료다."""
    moved, turned = math.dist((before["x"], before["y"]), (after["x"], after["y"])), turn_deg(before["deg"], after["deg"], PARTS[name][1])
    row = {"시각": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "장비": "실제" if real else "연습", "부품": name, "부품 각도": round(before["deg"], 2),
           "턱 각도(부품 기준)": round((job["rz"][0] + JAW0_DEG - before["deg"]) % 120, 1), "손끝 높이_mm": round(job["tip_up"], 1), "닿는 거리 차이_mm": round(job["gap"], 2),
           "밀린 거리_mm": round(moved, 2), "돈 각도": round(turned, 2)}
    path = HERE / "captures" / "squeeze_log.csv"
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.DictWriter(f, list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"\n물면서 부품이 {moved:.1f} mm 밀리고 {turned:+.1f}° 돌았습니다. 새로 잰 자리와 각도로 다시 계산합니다\n  기록: {path}")
    if moved < 0.3 and abs(turned) < 0.5:
        print("  거의 안 움직였습니다. 자리가 잘 맞았거나, 손가락이 안 닿은 것입니다. 손가락이 닿았는지 보세요")


def save_check(name: str, real: bool, part: dict, job: dict, found: dict) -> None:
    """한 줄 저장하고, 이번 실행에서 같은 부품을 잰 결과를 모아 보여 준다."""
    row = {"시각": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "장비": "실제" if real else "연습", "부품": name, "놓기 전 각도": part["deg"],
           "목표 각도": TARGET_DEG[name], "돌린 각도": round(job["turn"], 1), "비켜 집은 거리_mm": round(math.dist(job["grip"], (part["x"], part["y"])), 1),
           "놓은 각도": found.get("deg", ""), "오차": found.get("error", ""), "자리 차이_mm": found.get("mm", ""), "이유": found["why"]}
    path = HERE / "captures" / "angle_log.csv"
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.DictWriter(f, list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    RESULTS.append(row["오차"])
    if found["why"]:
        print(f"\n확인: 각도를 재지 못했습니다 ({found['why']})")
    else:
        print(f"\n확인: 놓은 각도 {found['deg']:.1f}°, 목표와 {found['error']:+.1f}° 차이, 자리 {found['mm']:.0f} mm 차이")
    e = [x for x in RESULTS if x != ""]
    if e:
        print(f"  지금까지 {len(RESULTS)}번 중 {len(e)}번 잼. 오차 크기 평균 {sum(map(abs, e)) / len(e):.1f}°, 가장 큰 오차 {max(map(abs, e)):.1f}°, 한쪽 쏠림 {sum(e) / len(e):+.1f}°, ±2° 안 {sum(abs(x) <= 2 for x in e)}번")
    print(f"  기록: {path}")


RESULTS: list = []


# ===== 화면 =====

def keep_shot(shot: tuple | None, name: str, when: str) -> None:
    """컬러와 깊이 사진을 captures/shots에 시각을 붙여 남긴다. 나중에 로봇 없이 각도를 다시 재 보고 틀어진 까닭을 찾는 자료다."""
    if shot is None:
        return
    folder = HERE / "captures" / "shots"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%m%d_%H%M%S}_{name}_{when}"
    cv2.imencode(".png", shot[0])[1].tofile(folder / f"{stem}.png")
    cv2.imencode(".tiff", shot[1].astype(np.float32))[1].tofile(folder / f"{stem}.tiff")


def save_photo(color: np.ndarray, eye: Eye, part: dict, job: dict) -> Path:
    """부품 방향(빨강), 목표 방향(흰색), 턱 자리(노랑)를 그린다."""
    out, z = color.copy(), eye.table_z(part["x"], part["y"]) + part["body"]

    def px(x, y):
        return eye.to_pixel(x, y, z)

    for deg, bgr, wide in (() if part["name"] == "unknown" else ((TARGET_DEG[part["name"]], (255, 255, 255), 8), (part["deg"], (40, 40, 230), 4))):
        a = math.radians(deg)
        cv2.arrowedLine(out, px(part["x"], part["y"]), px(part["x"] + 40 * math.cos(a), part["y"] + 40 * math.sin(a)), bgr, wide, cv2.LINE_AA)
    for k in range(3):
        a = math.radians(job["rz"][0] + JAW0_DEG + 120 * k)
        u, v, (gx, gy), r = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a)), job["grip"], job["radius"]
        box = [px(gx + (r + d) * u[0] + w * v[0], gy + (r + d) * u[1] + w * v[1]) for d, w in ((0, -7), (JAW_T, -7), (JAW_T, 7), (0, 7))]
        cv2.polylines(out, [np.array(box, np.int32)], True, (0, 215, 255), 4, cv2.LINE_AA)
    path = HERE / "captures" / "pick_align.png"
    path.parent.mkdir(exist_ok=True)
    cv2.imencode(".png", out)[1].tofile(path)
    return path


def side(turn: float) -> str:
    return f"{'반시계' if turn > 0 else '시계'}로 {abs(turn):.1f}°"


def demo_unknown() -> None:
    """모서리가 잘린 미등록 부품의 합성 깊이점을 사용한 오프라인 파지 계획."""
    from types import SimpleNamespace

    x, y = np.mgrid[-90:90:0.5, -90:90:0.5]
    target = (np.abs(x) < 27) & (np.abs(y) < 23) & (x + y < 42)
    floor = -90.0
    z = np.where(target, floor + 25, floor)
    x, y = x + 285, y - 170
    thing = dict(x=285., y=-170., px=x[target], py=y[target], h=z[target] - floor,
                 at=np.nonzero(target), edge=False)
    eye = SimpleNamespace(find=lambda depth: [thing], table_z=lambda x, y: floor,
                          to_base=lambda depth: (x, y, z))
    limits = robot_io.load_limits(CODE / "D6" / "robot.json")
    part = look(eye, "unknown", z, (0, 0))
    job = plan(eye, limits, part, (0, 0))
    print(f"합성 깊이점으로 계산한 미등록 부품의 파지 중심 {job['grip']}, "
          f"바닥 기준 높이 {job['tip_up']:.1f} mm, 첫 턱 방향 {(job['rz'][0] + JAW0_DEG) % 360:.1f}°, "
          f"예상 접촉 거리 차이 {job['gap']:.2f} mm, 이송 회전 {job['turn']:.1f}°")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    if args == ["unknown", "demo"]:
        demo_unknown()
        return
    real, names = "real" in args, [a for a in args if a in PARTS]
    auto = "auto" in args
    unknown = "unknown" in args
    if unknown:
        options = [a for a in args if a.startswith("preset=")]
        if any(a not in ("unknown", "real", "over") and not a.startswith(("deg=", "preset=")) for a in args):
            raise SystemExit("사용법: python pick_align.py unknown [real preset=N] [over]")
        if len(options) > 1 or (real and not options):
            raise SystemExit("실물에 맞는 그리퍼 파지 번호 하나를 preset=N으로 지정하세요.")
        if options:
            number = options[0].split("=", 1)[1]
            if not number.isdecimal() or int(number) not in gripper_io.GRIP_SIGNALS:
                raise SystemExit("preset에는 유효한 그리퍼 파지 번호를 입력하세요.")
        GRIP_PRESET["unknown"] = int(number) if options else 1  # 연습 모드에는 출력 없음
    elif (len(names) != 1 and not (auto and not names)) or any(a not in (*PARTS, "auto", "real", "check", "twice", "over", "center") and not a.startswith("deg=") for a in args):
        raise SystemExit(__doc__)
    refs = anypart.load_refs() if auto else None
    if auto and not refs:
        raise SystemExit("refs 폴더에 부품이 없습니다. new_part.py로 먼저 등록하세요.")
    name = "unknown" if unknown else names[0] if names else "hub"  # auto면 사진을 보고 바뀐다
    limits = robot_io.load_limits(CODE / "D6" / "robot.json")
    if limits.home_pose is None:
        raise SystemExit("robot.json에 홈 포즈가 없습니다. code/D6에서 python 1_save_home.py real을 먼저 실행하세요.")
    shift = CODE / "D6" / "offset.json"
    shift = json.loads(shift.read_text(encoding="utf-8")) if shift.exists() else {}
    offset = float(shift.get("dx_mm", 0)), float(shift.get("dy_mm", 0))  # 사진 좌표 + offset = 로봇에 보낼 좌표
    fix = HERE / "grip_fix.json"  # 사진 좌표와 로봇 좌표의 어긋남. 실제로 집고 놓은 자리와 찍힌 자리로 구했다
    fix = json.loads(fix.read_text(encoding="utf-8")) if real and fix.exists() else None
    if fix:
        offset = 0.0, 0.0  # D6 보정값 대신 쓴다
        GRIP_SHIFT[:] = fix.get("shift", [0.0, 0.0])
        print(f"어긋남 보정을 씁니다: {fix['turn_deg']:+.1f}°, 그리퍼 치우침 {math.hypot(*GRIP_SHIFT):.1f} mm, 잰 날 {fix['date']}")
    eye = Eye(CODE, fix)
    center, rows, missed = "center" in args, [], 0
    if center and name not in ("stator", "hub"):
        raise SystemExit("가운데 맞추기는 둥근 부품으로 합니다: python pick_align.py stator real center")
    gripper_io.GRIPPER_DOS = GRIPPER_DOS
    gripper_io.WAIT_PRESET, gripper_io.GRIP_PRESET_BY_CLASS = WAIT_PRESET, {name: GRIP_PRESET[name]}

    base = limits  # robot.json의 tool_offset_mm은 쓰지 않는다. 길이는 FINGER_MM
    camera = robot = gripper = world = None
    try:
        if real:
            scene, camera = open_camera()
        else:
            print("연습입니다. 아무것도 움직이지 않습니다.")
            deg = next((float(a[4:]) for a in args if a.startswith("deg=")), 25.0)
            world = sim.World(eye.floor, eye, offset, 1)
            world.items = [{"kind": "unregistered_sample" if unknown else SIM_KIND[name], "x": 285.0, "y": -170.0, "deg": deg, "slip": [0.0]}]
            if auto and not names:  # 이름을 안 적으면 세 부품을 함께 놓는다
                world.items = [{"kind": SIM_KIND[n], "x": x, "y": y, "deg": deg + turn, "slip": [0.0]} for n, x, y, turn in (("motor", 330.0, -190.0, 100.0), ("stator", 240.0, -130.0, 0.0), ("hub", 240.0, -225.0, 50.0))]
        robot = robot_io.connect(real, limits)
        gripper = gripper_io.connect_gripper(real, limits, robot, name)
        first, over = True, "over" in args
        while True:
            if not robot_io.at_home(robot, limits):
                raise Stop("로봇이 촬영 자세(홈)가 아닙니다. 9_app.py의 「촬영 대기 자세로 보내기」로 보낸 뒤 앱을 끄고 다시 하세요.")
            limits, tcp = match_tcp(robot, base, FINGER_MM)
            shot = scene.capture(camera) if real else world.shoot()
            if shot is None:
                raise Stop("사진을 찍지 못했습니다. 카메라 전원과 케이블을 보세요.")
            try:
                if auto and not center:
                    part, job = choose(eye, limits, shot, *look_many(eye, shot[1], offset, refs, names[0] if names else None), offset)
                else:
                    part = look(eye, name, shot[1], offset, refs, not center)
                    job = plan(eye, limits, part, offset)
                if auto:
                    name = part["name"]
                    if real:
                        gripper._grip = gripper_io.GRIP_SIGNALS[GRIP_PRESET[name]]
                    print(f"\n알아본 부품: {PARTS[name][0]}, 파지 {GRIP_PRESET[name]}번. 겹쳐 본 차이(작을수록 닮음) {part['table']}")
                if center:
                    job["steps"] = plan_center(job)
                if over:
                    job["steps"] = plan_over(eye, part, job, offset)
                job["steps"] = check_arm(limits, robot.joints_deg(), job["steps"], FINGER_MM)
            except (Stop, CannotMeasure) as e:
                if not real:
                    raise
                print("움직이지 않았습니다:", e)
                if input("고친 뒤 Enter, 끝내려면 q > ").strip().lower() == "q":
                    break
                continue
            NOW["name"] = name
            if real and not over:
                keep_shot(shot, name, "before")
            photo = save_photo(shot[0], eye, part, job)
            if unknown:
                print(f"미등록 부품: 깊이 형상으로 파지 계산. 회전 명령 0°, 놓는 위치 {PLACE_XY}")
            else:
                print(f"\n{PARTS[name][0]}: X {part['x']:.0f} Y {part['y']:.0f}, 지금 {part['deg']:.1f}° → {side(job['turn'])} 돌려 {TARGET_DEG[name]}°로 놓기" if not over else f"\n{PARTS[name][0]} 가운데: X {part['x']:.0f} Y {part['y']:.0f}. 집지 않고 그 위에 섭니다")
            print(f"  몸통 높이 {part['body']:.0f} mm, 턱이 닿는 지름 {job['radius'] * 2:.0f} mm, 닿는 거리 차이 {job['gap']:.1f} mm, 최소 접촉 폭 {job['width']:.1f} mm, 손끝 높이 {job['tip_up']:.0f} mm, 손목 {job['rz'][0]:.0f}° → {job['rz'][1]:.0f}°\n  사진: {photo}")

            def measured() -> bool:
                print(f"\n  멈췄습니다. 손가락 끝이 부품 맨 위에서 약 {job['above'] / 10:.0f} cm 위여야 하고, 턱 방향이 사진의 노란 네모와 같아야 합니다.")
                return input("  맞으면 손을 빼고 y, 아니면 Enter (홈으로 돌아갑니다) > ").strip().lower() == "y"

            print(f"  펜던트 TCP {tcp:.0f} mm, 코드가 더하는 길이 {limits.tool_offset_mm:.0f} mm")
            if real:
                if hasattr(os, "startfile"):
                    os.startfile(photo)
                if input("사진이 맞고, 비상정지 옆에 사람이 있고, 작업대에 손이 없으면 Enter (끝내려면 q) > ").strip():  # Enter만 눌러야 움직인다
                    break
            gripper.release()  # 내려가기 전에 다 벌린다
            if real:
                time.sleep(gripper_io.GRIP_WAIT_S)
            if over:
                run(robot, limits, gripper, job["steps"], real, (lambda: input("\n  멈췄습니다. 그리퍼 가운데와 부품 가운데가 어느 쪽으로 몇 mm 다른지 보세요. 다 봤으면 손을 빼고 Enter > ") is not None) if real else None, world, ask_at=2)
                robot_io.move_home(robot, limits)
                if not real or input("\n부품을 다른 자리에 놓고 Enter, 끝내려면 q > ").strip().lower() == "q":
                    break
                continue
            asking = measured if real and first else None
            again = not unknown and not center and not is_round(part)
            if again and "twice" not in args:
                print("  둥글지 않은 부품이라 한 번 물었다 놓고 다시 찍은 뒤 집습니다")
            if again or ("twice" in args and not center):
                if not run(robot, limits, gripper, check_arm(limits, robot.joints_deg(), plan_center(job), FINGER_MM), real, asking, world):
                    robot_io.move_home(robot, limits)
                    raise Stop("높이나 턱 방향이 달라 집지 않고 홈으로 돌아왔습니다.")
                robot_io.move_home(robot, limits)
                shot = scene.capture(camera) if real else world.shoot()
                if shot is None:
                    raise Stop("사진을 찍지 못했습니다.")
                if auto:
                    found, why = look_many(eye, shot[1], offset, refs, None, (part["x"], part["y"]))
                    if not found:
                        raise Stop(why[0])
                    now = found[0]
                else:
                    now = look(eye, name, shot[1], offset)
                if now["name"] != name:
                    raise Stop(f"다시 찍으니 {now['name']}(으)로 보입니다.")
                if real:
                    keep_shot(shot, name, "squeezed")
                save_squeeze(name, real, part, now, job)
                part, job = now, plan(eye, limits, now, offset, job["rz"][0])  # 같은 손목 각도로 물어야 다시 밀리지 않는다
                job["steps"], asking = check_arm(limits, robot.joints_deg(), job["steps"], FINGER_MM), None
                if real and input("작업대에 손이 없으면 Enter, 끝내려면 q > ").strip():
                    break
            done = run(robot, limits, gripper, job["steps"], real, asking, world)
            robot_io.move_home(robot, limits)
            if not done:
                raise Stop("높이나 턱 방향이 달라 집지 않고 홈으로 돌아왔습니다. 잰 높이를 적어 두고 원인을 찾은 뒤 다시 하세요.")
            first = False
            if center:
                if real and input("\n닫혔을 때 세 손가락이 모두 부품에 닿았으면 Enter, 아니면 n > ").strip().lower() == "n":
                    missed += 1
                    print("이번 것은 세지 않습니다.")
                    if missed == 2:
                        raise Stop(f"두 번 안 닿았습니다. JRT GUI에서 파지위치 {GRIP_PRESET[name]}번의 설정위치를 0.00으로 낮춰 저장하고 다시 하세요. 0.00에서도 안 닿으면 손가락 안쪽에 패드를 붙여야 합니다.")
                else:
                    shot = scene.capture(camera) if real else world.shoot()
                    if shot is None:
                        raise Stop("사진을 찍지 못했습니다.")
                    now, tip = look(eye, name, shot[1], offset, refs, False), job["steps"][1][1]
                    rows.append({"x": tip.x_mm - offset[0], "y": tip.y_mm - offset[1], "rz": tip.rotation_deg[2], "seen_x": now["x"], "seen_y": now["y"]})
                    print(f"{len(rows)}/{CENTER_N}: 그리퍼 가운데가 부품 가운데에서 X {job['grip'][0] - now['x']:+.1f}  Y {job['grip'][1] - now['y']:+.1f} mm 어긋나 있었습니다")
                if len(rows) < CENTER_N:
                    if real and input(f"\n부품을 {CENTER_WHERE[len(rows)]}에 놓고 손을 뺀 뒤 Enter, 끝내려면 q > ").strip().lower() == "q":
                        break
                    continue
                got = fit_center(rows, fix)
                print(f"\n맞춘 결과: 남는 오차 평균 {got['left_mm']:.1f} mm, 처음 보는 자리에서 가장 큰 오차 {got['check_mm']:.1f} mm")
                if got["check_mm"] > 2.5 or np.ptp([q["y"] for q in rows]) < 80 or np.ptp([q["rz"] for q in rows]) < 40:
                    raise Stop("자리나 부품 각도가 너무 비슷하거나 잰 값이 들쭉날쭉해서 저장하지 않았습니다. 네 귀퉁이로 넓게, 매번 다른 각도로 놓고 다시 하세요.")
                if real:
                    keep = HERE / "grip_fix.json"
                    if keep.exists():
                        keep.replace(HERE / "grip_fix_old.json")
                    keep.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
                    print("grip_fix.json에 저장했습니다. 다음 실행부터 모든 부품에 씁니다.")
                break
            if "check" in args:
                quit_now = False
                for attempt in range(FIX_MAX + 1):
                    shot = scene.capture(camera) if real else world.shoot()
                    if shot is not None:  # 못 쟀을 때 까닭을 볼 수 있게 놓은 모습을 남긴다
                        photo = HERE / "captures" / "placed.png"
                        cv2.imencode(".png", shot[0])[1].tofile(photo)
                        cv2.imencode(".tiff", shot[1].astype(np.float32))[1].tofile(photo.with_name("placed_depth.tiff"))
                        print(f"\n  놓은 뒤 사진: {photo}")
                    found = check_placed(eye, name, shot[1], offset, refs) if shot is not None else {"why": "사진을 찍지 못함"}
                    if real:
                        keep_shot(shot, name, f"placed{attempt}")
                    if attempt:
                        RESULTS.pop()  # 다시 맞춘 뒤의 값으로 센다
                    save_check(name, real, part, job, found)
                    save_turn(name, real, part["deg"], job, found, attempt)
                    if found["why"] or abs(found["error"]) <= FIX_OVER_DEG or attempt == FIX_MAX:
                        break
                    print(f"\n{abs(found['error']):.1f}° 틀어져서 놓은 자리에서 다시 맞춥니다 ({attempt + 1}/{FIX_MAX})")
                    part = found["part"]
                    job = plan(eye, limits, part, offset)
                    job["steps"] = check_arm(limits, robot.joints_deg(), job["steps"], FINGER_MM)
                    if real and input("작업대에 손이 없으면 Enter, 그만두려면 q > ").strip():
                        quit_now = True
                        break
                    run(robot, limits, gripper, job["steps"], real, None, world)
                    robot_io.move_home(robot, limits)
                if quit_now:
                    break
            if not real:
                if unknown:
                    if not world.items or math.dist((world.items[0]["x"], world.items[0]["y"]), PLACE_XY) > 10:
                        raise Stop("연습에서 부품이 놓는 위치에 도달하지 못했습니다.")
                    print("연습 완료: 미등록 부품을 방향 유지로 이송했습니다.")
                    break
                o = min(world.items, key=lambda q: math.dist((q["x"], q["y"]), PLACE_XY))
                print(f"\n연습 결과: 목표와 {abs(turn_deg(o['deg'], TARGET_DEG[name], PARTS[name][1])):.2f}° 차이로 놓였습니다.")
                break
            if input("\n끝났습니다. 벨트의 부품을 치우고, 공급 자리에 남은 부품이 없으면 새로 놓은 뒤 Enter, 끝내려면 q > ").strip().lower() == "q":
                break
    except (Stop, CannotMeasure, robot_io.SafetyError, KeyboardInterrupt) as e:
        print(f"\n멈춤: {e or '사용자가 그만뒀습니다.'}")
        raise SystemExit(1) from None
    finally:
        for thing, off in ((gripper, "disconnect"), (robot, "close"), (camera, "disconnect")):
            if thing is not None:
                getattr(thing, off)()


if __name__ == "__main__":
    main()
