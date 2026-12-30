"""부품 하나를 찍고 → 각도를 재고 → 틀어지지 않는 각도로 집고 → 옮기면서 돌리고 → 정해진 방향으로 벨트에 놓는다.

실행: python pick_align.py hub          연습. 아무것도 움직이지 않는다
      python pick_align.py hub real     실제 로봇
      python pick_align.py auto real    부품 이름을 적지 않는다. refs 폴더의 부품 가운데 무엇인지, 몇 도인지, 어디를 잡을지 스스로 정한다
                                        부품을 여러 개 놓아도 된다. 집기 쉬운 것부터 스스로 골라 하나씩 집는다
      python pick_align.py auto motor real
                                        여러 부품 가운데 모터만 집는다
      부품: hub(허브)  motor(스텝모터)  stator(스테이터)  eraser(지우개, 시험용)
      deg=30                            연습에서 부품을 놓는 각도
      check                             놓고 홈으로 온 뒤 다시 찍어 몇 도 틀어졌는지 재고 captures/angle_log.csv에 한 줄 더한다
                                        1.8°보다 틀어졌으면 다시 집어 맞춘다. 두 번까지
      over                              집지 않는다. 그리퍼 가운데를 부품 가운데 위 2 cm에 세워 얼마나 벗어나는지 눈으로 본다
      twice                             네모난 부품은 적지 않아도 이렇게 한다. 제자리에서 한 번 물었다 놓고 다시 찍은 뒤 집는다. 물면서 돌아간 각도까지 넣어 돌리므로 더 정확하고, 30초쯤 더 걸린다
      python pick_align.py stator real center
                                        가운데 맞추기. 둥근 부품을 제자리에서 물었다 놓으면 부품이 그리퍼 가운데로 온다. 다섯 자리에서 찍어 grip_fix.json을 고친다. 모든 부품에 쓴다
못 집어도 모르고 끝까지 움직이니 사람이 보고 있어야 한다.
긴 이동은 2초 안팎으로 나눠 보낸다. 작업 화면(screen.py)에서 「정지」를 누르면 지금 가던 토막만 끝내고 선다. 홈으로 돌아가는 이동(5초 안팎)은 끝까지 간다.
이것은 안전 정지가 아니다. 급하면 펜던트 비상정지를 누른다.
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
import basket
import sim
from part_angle import PARTS, CannotMeasure, Eye, heights, measure, turn_deg

HERE = Path(__file__).resolve().parent
# 로봇, 카메라, 그리퍼 파일(D5~D8)이 있는 수업 저장소의 code 폴더. 이 폴더가 수업 저장소의 project 안에 있거나, 수업 저장소(team-robot-lab)와 나란히 있으면 찾는다
CODE = next((p for p in (HERE.parents[1] / "code", HERE.parents[1] / "team-robot-lab" / "code", HERE.parents[1] / "vision-ai-robot-lab" / "code") if (p / "D6" / "robot_io.py").exists()), None)
if CODE is None:
    raise SystemExit(f"수업 저장소를 찾지 못했습니다. {HERE.parents[1] / 'team-robot-lab'} 자리에 team-robot-lab 폴더를 두세요.")
for day in ("D3", "D5", "D6", "D8"):
    sys.path.insert(0, str(CODE / day))
robot_io = importlib.import_module("robot_io")      # 이동과 안전 검사는 D6 파일을 그대로 쓴다
robot_view = importlib.import_module("robot_view")  # 관절값으로 팔 자세를 계산하는 D3 로봇 모델
gripper_io = importlib.import_module("gripper_io")  # 여닫기는 D8 파일을 그대로 쓴다

# ---------- 바꿔 쓰는 값 ----------
# 작업대에 붙인 각도기 용지에 맞춘다. 12/30 사진에서 용지의 선을 재서 구하고, 카메라가 기운 만큼(0.37°) 바로잡았다. 용지를 다시 붙이면 다시 재야 한다
FRONT_DEG = -97.4          # 용지의 0° 화살표가 로봇 베이스 +X에서 돌아간 각도. 용지에 X+라고 적혀 있지만 사진 오른쪽(로봇 -Y 쪽)을 향해 붙어 있다. 부품 앞을 이쪽으로 놓는다
PLACE_XY = (314.2, -22.5)  # 놓는 자리. 용지 ② 원의 가운데 (로봇 좌표 mm). rotation_check의 사진 좌표로는 (311, -7)이다
BELT_UP_MM = 0.0           # 놓는 자리가 안 보일 때, 그 자리가 작업대보다 얼마나 높은가(컨베이어 윗면 높이). 벨트를 놓으면 자로 재서 넣는다
SUPPLY_XY = (279.8, -211.0)  # 집는 자리. 용지 ① 원의 가운데. 여기가 아니어도 카메라에 보이면 집는다
TARGET_DEG = {name: FRONT_DEG for name in ("hub", "motor", "stator", "eraser")}  # 놓을 때 방향 (로봇 베이스 각도). 코드 안의 각도는 모두 로봇 베이스 기준이고, 화면에는 shown으로 바꿔 보인다
GRIP_PRESET = {"stator": 5, "hub": 6, "motor": 7, "eraser": 3}  # JRT GUI에 저장한 파지 위치 번호 (1 컵, 2 인형, 4 다 오므림)
GRIPPER_DOS = (1, 0, 2, 3)  # 그리퍼 입력 1~4에 물린 로봇 DO 번호. 우리 로봇은 DO 0과 1이 서로 바뀌어 물려 있다(12/29 확인)
CLOSE_WAIT_S = {"eraser": 10.0}  # 닫기 신호 뒤 들기까지 기다리는 시간. 파지 3번(지우개)은 속도 10%라 오래 걸린다
CLOSE_WAIT_ELSE = 4.0     # 파지 5~7번. 덜 물린 채 들리면 늘린다. 12/30에 6초에서 줄였다
OPEN_WAIT_S = (0.6, 1.4)  # 열기 신호를 두 번 보낸다. 첫 신호 뒤, 두 번째 신호 뒤 기다리는 시간. 끝까지 여는 데 1.3초이고, 신호를 다시 보내는 동안에도 열린다
WAIT_PRESET = 1            # 다 벌리는 대기 위치 번호
OPEN_MM = 110.0            # 다 벌렸을 때 세 턱 안쪽 지름
TRAVEL_MM_S, NEAR_MM_S = 60.0, 40.0  # 옮기고 올릴 때, 내려갈 때 속도. 60은 robot.json의 상한이다
STOP_EVERY_S = 2.0         # 긴 이동을 이 시간쯤으로 나눠 보낸다. 줄이면 더 빨리 서지만 토막마다 0.3초쯤 더 걸린다
SAFE_Z = -30.0             # 옮길 때 손가락 끝 높이 (로봇 좌표 mm)
FIX_LIFT_MM = 15.0         # 놓은 자리에서 다시 맞출 때는 이만큼만 들고 돌린다. SAFE_Z까지 올라갔다 오지 않는다
# ---------- 잘 안 바꾸는 값 ----------
GRIP_DEPTH = {"eraser": 16.0, "motor": 13.0}  # 몸통 윗면에서 손가락 끝까지 내려가는 깊이. 모터는 10이면 위쪽만 물려 놓을 때 떨어졌고, 20이면 높이 10 mm인 커넥터에 걸려 5 mm 밀렸다(12/30)
DEPTH_ELSE = 6.0           # 나머지 부품. 실제 장비에서 16은 약 1 cm 낮았다(12/29)
FINGER_ROOM = 26.0         # 다른 높이를 찾아볼 때 맨 위(축, 단자대)에서 이보다 깊이 내리지 않는다
FINGER_LONG = 42.0         # 어떤 때에도 맨 위에서 이보다 깊이 내리지 않는다. 손가락은 60 mm(code/D8의 JAW_LENGTH_MM)라 그리퍼 몸체까지 18 mm 남는다
LEDGE_ROOM = 6.0           # 손가락 끝은 아래에 튀어나온 것(커넥터, 다리)보다 이만큼은 위에 있어야 한다
PLACE_GAP = 1.0            # 벨트에서 이만큼 위에서 놓는다
JAW0_DEG = 59.3            # 첫 턱이 도구 X축에서 돌아간 각도. 조가 잰 값은 59(code/D7/2_move_path.py), 12/29 실제로 문 결과 세 번으로는 59.3
WRIST_DEG = (-150.0, 150.0)
JAW_W, JAW_T, CLOSED_MM = 14.0, 8.0, 35.0
FINGER_MM = 296.0          # 플랜지~손가락 끝 길이. 12/29 실제 장비에서 벌린 손끝이 작업대에 거의 닿은 자리로 계산했다 (길어야 296)
OVER_MM = 20.0             # over에서 부품 맨 위와 손가락 끝 사이
FIX_OVER_DEG = 1.8         # check에서 이보다 틀어졌으면 놓은 자리에서 다시 집어 맞춘다. 양품은 ±2°다. 한 번에 34초쯤 걸려 12/30에 1.0에서 올렸다
OK_DEG = 2.0               # 이 안이면 양품
FIX_MAX = 2                # 다시 맞추는 최대 횟수
CENTER_N = 5
CENTER_WHERE = ("사진 가운데", "사진 왼쪽 위", "사진 왼쪽 아래", "사진 오른쪽 아래", "사진 오른쪽 위")  # 첫 자리는 가운데
TURN_DEG_S = 60.0          # 직선 이동 중 가장 빨리 도는 관절의 속도 상한. 넘으면 이동을 늦춘다
BEND_DEG = 10.0            # 팔꿈치나 손목이 곧게 펴진 자세에서 이만큼은 떨어져 있어야 한다
PARTS["unknown"] = ("모르는 물건", 360.0)  # 이름을 몰라도 자리와 크기만으로 집어 바구니에 넣는다. basket.json이 있을 때만 한다
TARGET_DEG["unknown"], CLOSE_WAIT_S["unknown"] = 0.0, 6.0
SIM_KIND = {"hub": "oldham_disc", "motor": "motor", "stator": "tmed_stator", "eraser": "eraser"}


class Stop(Exception):
    """더 가면 안 된다. 이유를 보여 주고 멈춘다."""


class Hidden(Stop):
    """무슨 부품인지는 아는데, 앞을 알려 주는 곳이 가려져 어느 쪽이 앞인지 모른다. args[1]에 찾은 자리가 있다."""


class Unknown(Stop):
    """아는 부품과 뚜렷이 다르게 생긴 물건이다."""


BASKET: dict = {"box": None, "missed": [], "turned": []}  # 바구니(basket.json)와, 집으려다 못 집은 자리들


def unknown_part(thing: dict) -> dict:
    """모르는 물건을 바구니로 옮길 부품처럼 다룬다. 앞을 모르므로 돌리지 않는다. 못 옮길 것이면 Stop."""
    if BASKET["box"] is None:
        raise Stop("모르는 물건입니다. 바구니를 정하면(python basket.py) 치울 수 있습니다.")
    body, top = heights(thing["h"])
    if top > basket.TOP_MAX:
        raise Stop(f"모르는 물건이 {top:.0f} mm로 높아 옮기지 못합니다. 사람이 치워 주세요.")
    if sum(math.dist((thing["x"], thing["y"]), q) < 15 for q in BASKET["missed"]) >= 2:
        raise Stop("모르는 물건을 두 번 집어 봤지만 안 집혔습니다. 사람이 치워 주세요.")
    x, y = anypart.middle(thing["px"], thing["py"], thing["h"])
    return {"name": "unknown", "x": x, "y": y, "deg": 0.0, "body": body, "top": top, "thing": thing, "auto": True}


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

def look(eye: Eye, name: str, depth: np.ndarray, offset: tuple[float, float], refs: dict | None = None, need_place: bool = True) -> dict:
    """공급 자리의 부품 하나를 잰다. 놓을 자리는 비어 있어야 한다."""
    things = eye.find(depth)
    spot = PLACE_XY[0] - offset[0], PLACE_XY[1] - offset[1]
    room = OPEN_MM / 2 + JAW_T + 5
    if need_place and any(np.hypot(t["px"] - spot[0], t["py"] - spot[1]).min() < room for t in things):
        raise Stop("벨트에 놓을 자리가 비어 있지 않습니다. 치우고 다시 하세요.")
    if len(things) != 1:
        raise Stop(f"물건이 {len(things)}개 보입니다. 공급 자리에 부품 하나만 두세요.")
    return look_auto(eye, things[0], refs) if refs else {**measure(name, things[0]), "thing": things[0]}


def shown(name: str, deg: float) -> float:
    """화면과 기록에 쓰는 각도. 용지의 0° 화살표가 0°, 위에서 봐서 반시계가 +다."""
    return turn_deg(0.0, deg - FRONT_DEG, PARTS[name][1])


def points(things: list[dict], me: dict) -> np.ndarray:
    """집을 부품이 아닌 다른 물건들의 점 (x, y, 높이). 턱이 내려갈 자리에 있는지 본다."""
    rest = [np.c_[t["px"], t["py"], t["h"]] for t in things if t is not me]
    got = np.vstack(rest) if rest else np.empty((0, 3))
    b = BASKET["box"]
    if b and b["height"] > 0:  # 바구니 벽은 사진 밖이라 안 보일 수 있다. 저장한 자리로 채워 손가락이 피하게 한다
        c = basket.corners(b)
        rim = np.vstack([c[k] + (c[(k + 1) % 4] - c[k]) * np.linspace(0, 1, 60)[:, None] for k in range(4)])
        got = np.vstack([got, np.c_[rim, np.full(len(rim), b["height"])]])
    return got


def occupies(thing: dict, spot: tuple[float, float]) -> bool:
    """이 물건이 놓는 자리를 차지하고 있는가. 바로 옆 칸의 물건은 아니다. 손가락이 그것에 닿는지는 plan_at에서 따로 본다."""
    return math.dist((thing["x"], thing["y"]), spot) < 50 or float(np.hypot(thing["px"] - spot[0], thing["py"] - spot[1]).min()) < 40


def look_many(eye: Eye, depth: np.ndarray, offset: tuple[float, float], refs: dict, want: str | None = None, near: tuple | None = None) -> tuple[list[dict], list[str]]:
    """사진 속 부품을 모두 알아본다. (집을 수 있는 후보들, 못 쓰는 것의 이유). want면 그 부품만, near면 그 자리에 가장 가까운 것 하나만."""
    things = eye.find(depth)
    spot = PLACE_XY[0] - offset[0], PLACE_XY[1] - offset[1]
    if any(occupies(t, spot) for t in things):
        raise Stop("벨트에 놓을 자리가 비어 있지 않습니다. 치우고 다시 하세요.")
    look_at = [t for t in things if not basket.holds(BASKET["box"], t)]
    if near is not None:
        look_at = sorted(look_at, key=lambda t: math.dist((t["x"], t["y"]), near))[:1]
        if not look_at or math.dist((look_at[0]["x"], look_at[0]["y"]), near) > 25:
            raise Stop("한 번 물었던 부품이 그 자리에 없습니다.")
    parts, why = [], []
    for t in look_at:
        try:
            part = {**look_auto(eye, t, refs), "others": points(things, t)}
        except Hidden as e:
            try:
                if near:
                    raise e
                part = {**hidden_part(t, e.args[1]), "others": points(things, t)}
            except Stop as no:
                why.append(f"X {t['x']:.0f} Y {t['y']:.0f}: {no.args[0]}")
                continue
        except Unknown as e:
            try:
                if want or near:
                    raise e
                part = {**unknown_part(t), "others": points(things, t), "table": e.args[1], "fill": basket.filled(BASKET["box"], things)}
            except Stop as no:
                why.append(f"X {t['x']:.0f} Y {t['y']:.0f}: {no.args[0]}")
                continue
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
    if why and ready:
        keep_shot(shot, "some", "refused")
    for w in why:
        print("  집을 수 없음:", w)
    if not ready:
        raise Stop("집을 수 있는 부품이 없습니다. " + (why[0] if why else "부품이 안 보입니다."))
    ready.sort(key=lambda q: (q[0]["name"] == "unknown", bool(q[0].get("reveal")), q[1]["score"]))  # 아는 부품을 먼저 하고 모르는 물건은 나중에 치운다
    if len(ready) == 1:
        return ready[0]
    out = shot[0].copy()
    print(f"\n집을 수 있는 부품이 {len(ready)}개 있습니다")
    for n, (part, job) in enumerate(ready, 1):
        print(f"  {n}번 {PARTS[part['name']][0]}: X {part['x']:.0f} Y {part['y']:.0f}, {shown(part['name'], part['deg']):.0f}°" + ("  ← 이것부터 집습니다" if n == 1 else ""))
        at = eye.to_pixel(part["x"], part["y"], eye.under(part["x"], part["y"]) + part["body"])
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
        if got["why"].startswith("아는 부품이 아닙니다") and min(got["table"].values(), default=1) > basket.UNKNOWN_COST:
            raise Unknown(got["why"], got["table"])
        if "name" in got:
            raise Hidden(got["why"], got)
        raise Stop(got["why"])
    name = got["name"]
    PARTS.setdefault(name, (name, float(refs[name]["period"])))
    TARGET_DEG.setdefault(name, FRONT_DEG)
    GRIP_PRESET[name] = refs[name]["preset"]
    body, top = heights(thing["h"])
    part = {"name": name, "x": got["x"], "y": got["y"], "deg": turn_deg(0.0, got["deg"], PARTS[name][1]), "body": body, "top": top, "thing": thing, "auto": True, "table": got["table"]}
    try:
        other = turn_deg(part["deg"], measure(name, thing)["deg"], PARTS[name][1])
    except (KeyError, CannotMeasure):
        return part  # 따로 만든 규칙이 없거나 그 규칙으로는 못 쟀다
    if abs(other) > 5:
        raise Stop(f"두 가지 방법으로 잰 각도가 {abs(other):.0f}° 다릅니다. 부품이 바로 놓였는지 보세요.")
    part["deg"] = turn_deg(0.0, part["deg"] + other / 2, PARTS[name][1])  # 두 방법은 틀리는 방향이 서로 달라, 가운데 값이 더 정확하다
    return part


# ===== 3. 최적 파지각 =====

def jaw_choices(part: dict, tip_up: float, every: bool = False) -> list[float]:
    """부품 방향에서 첫 턱까지의 각도 가운데 부품이 틀어지지 않는 것들. 세 턱은 120°마다 있다. every면 옆 물건을 피하려고 둥근 부품의 모든 각도를 본다."""
    name = part["name"]
    if every:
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
        good = [g for g in good if away[g] > (18 if every else max(away.values()) - 12)]  # 18°면 반지름 20 mm에서 손가락 반 폭에 가깝다
    return [g + 120 * k for g in good for k in range(3)]


def touch(part: dict, tip_up: float, jaw0: float) -> tuple[tuple[float, float], float, float]:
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
    low = (t["h"] > tip_up - LEDGE_ROOM) & (t["h"] <= tip_up)  # 손가락 끝 바로 아래에 튀어나온 것이 있으면 걸려서 부품이 밀린다
    for u in dirs if low.any() else ():
        along, across = (t["px"][low] - g[0]) * u[0] + (t["py"][low] - g[1]) * u[1], (t["py"][low] - g[1]) * u[0] - (t["px"][low] - g[0]) * u[1]
        if ((along > mean + 1.5) & (np.abs(across) < JAW_W / 2 + 1)).sum() > 60:
            raise Stop("손가락이 내려갈 자리 아래에 튀어나온 곳이 있습니다.")
    return (float(g[0]), float(g[1])), mean, max(reach) - min(reach)


def hidden_part(thing: dict, got: dict) -> dict:
    """앞이 가려진 부품. 제자리에서 반 바퀴 돌려 놓으면 가려졌던 쪽이 카메라에 보인다. 같은 자리에서 두 번 해도 모르면 Stop."""
    times = sum(math.dist((thing["x"], thing["y"]), q) < 25 for q in BASKET["turned"])
    if times >= 2:
        raise Stop("돌려 놓아 봐도 앞을 모르겠습니다. 사진 가운데 쪽으로 옮겨 주세요.")
    name = got["name"]
    body, top = heights(thing["h"])
    PARTS.setdefault(name, (name, 360.0))
    TARGET_DEG.setdefault(name, FRONT_DEG)
    return {"name": name, "x": got["x"], "y": got["y"], "deg": turn_deg(0.0, got["deg"], PARTS[name][1]), "body": body, "top": top, "thing": thing, "auto": True, "table": got["table"], "reveal": 90.0 if times else 180.0}  # 반 바퀴로 안 보이면 다음에는 90°


def weight_center(thing: dict) -> tuple[float, float]:
    """물건 전체가 같은 재료라고 보고 구한 무게중심. 칸마다 바닥에서 윗면까지 차 있다고 본다. 속이 비었거나 추가 든 것은 맞지 않는다."""
    x0, y0 = float(thing["px"].mean()), float(thing["py"].mean())
    m = anypart.grid(thing["px"] - x0, thing["py"] - y0, thing["h"])
    i, j = np.nonzero(m > anypart.LOW_MM)
    w = m[i, j]
    return x0 + float((j * w).sum() / w.sum() - anypart.HALF) * anypart.CELL_MM, y0 + float((i * w).sum() / w.sum() - anypart.HALF) * anypart.CELL_MM


def hold(x: np.ndarray, y: np.ndarray, h: np.ndarray, grip: tuple[float, float], jaw0: float, radius: float, tip_up: float) -> float:
    """세 손가락 가운데 가장 얕게 닿는 것이 손가락 끝에서 위로 몇 mm 닿는가. 닿는 면 바로 뒤 10 mm의 높이를 손가락 폭에서 평균 낸다. 팔 끝처럼 얇거나 좁게 닿으면 작다."""
    dx, dy, out = x - grip[0], y - grip[1], []
    for k in range(3):
        a = math.radians(jaw0 + 120 * k)
        along, across = dx * math.cos(a) + dy * math.sin(a), dy * math.cos(a) - dx * math.sin(a)
        on = (along > radius - 10) & (along < radius + 1)
        out.append(np.mean([max(0.0, float(h[w].max()) - tip_up) if (w := on & (np.abs(across - c) < 1.5)).any() else 0.0 for c in np.arange(-6, 7, 3.0)]))
    return float(min(out))


def plan_unknown(eye: Eye, limits, part: dict, offset: tuple[float, float]) -> dict:
    """모르는 물건을 잡을 자리를 고른다. 무게중심 둘레의 여러 자리와 턱 각도, 깊이를 다 해 보고 가장 나은 것을 쓴다.

    점수 = 무게중심에서 떨어진 mm × 0.1 + 가장 얕게 닿는 손가락이 15 mm에서 모자란 mm × 0.2 + 손목이 도는 각도 × 0.01.
    무게중심에서 멀리 잡으면 들 때 기울어 빠지고, 얕게 닿으면 미끄러진다."""
    t, home_rz = part["thing"], limits.home_pose.rotation_deg[2]
    cx, cy = weight_center(t)
    few = {"px": t["px"][::4], "py": t["py"][::4], "h": t["h"][::4]}  # 여러 번 해 보므로 점을 줄여서 빨리 본다
    ready, why = [], None
    for dx in np.arange(-24, 25, 12.0):
        for dy in np.arange(-24, 25, 12.0):
            near = np.hypot(few["px"] - cx - dx, few["py"] - cy - dy) < 12
            if math.hypot(dx, dy) > 30 or near.sum() < 100:
                continue
            tall = float(np.percentile(few["h"][near], 80))
            here = {**part, "x": cx + dx, "y": cy + dy, "body": tall, "thing": few}
            for tip_up in dict.fromkeys(round(max(6.0, tall * q, tall - FINGER_ROOM), 1) for q in (0.35, 0.5)):
                for a in range(0, 120, 15):
                    rz = min((home_rz + turn_deg(home_rz, a - JAW0_DEG + 120 * k) for k in range(3)), key=lambda v: abs(v - home_rz))
                    try:
                        grip, radius, gap = touch(here, tip_up, rz + JAW0_DEG)
                        if blocked(part["others"], grip, rz + JAW0_DEG, radius, tip_up, 2.0):
                            raise Stop("옆 물건이 가까워 손가락이 들어갈 자리가 없습니다. 부품 사이를 띄우세요.")
                    except Stop as e:
                        why = why or e
                        continue
                    far = math.dist(grip, (cx, cy))
                    score = 0.1 * far + gap + 0.01 * abs(rz - home_rz) + 0.2 * max(0.0, 15 - hold(few["px"], few["py"], few["h"], grip, rz + JAW0_DEG, radius, tip_up))
                    ready.append((score, {**here, "thing": t, "x": grip[0], "y": grip[1]}, tip_up, rz, far))
    for score, here, tip_up, rz, far in sorted(ready, key=lambda q: q[0])[:12]:  # 좋은 것부터 모든 점으로 다시 확인한다
        try:
            return {**plan_at(eye, limits, here, offset, tip_up, rz), "score": score, "far": far, "center": (cx, cy)}
        except Stop as e:
            why = e
    raise why or Stop("모르는 물건을 잡을 자리를 찾지 못했습니다.")


def blocked(others: np.ndarray, grip: tuple[float, float], jaw0: float, radius: float, tip_up: float, room: float = 5.0) -> bool:
    """벌린 턱이 내려가 닫히는 길에 다른 물건이 있는가. 자리 오차를 생각해 둘레를 room만큼 넓게 본다."""
    tall = others[others[:, 2] > tip_up - 5]
    dx, dy = tall[:, 0] - grip[0], tall[:, 1] - grip[1]
    for k in range(3):
        a = math.radians(jaw0 + 120 * k)
        along, across = dx * math.cos(a) + dy * math.sin(a), dy * math.cos(a) - dx * math.sin(a)
        if ((along > radius - room) & (along < OPEN_MM / 2 + JAW_T + room) & (np.abs(across) < JAW_W / 2 + room)).any():
            return True
    return False


# ===== 4. 경로 =====

LEARN_N, LEARN_MAX_MM = 5, 6.0  # 최근 몇 번으로 배우나. 이보다 크게 어긋난 것은 사람이 건드린 것으로 보고 버린다
LEARNED: dict[str, list] = {}  # 부품마다 물린 자리가 계산에서 벗어난 양(mm). 손목이 0°일 때의 X, Y. grip_learn.json에 남긴다


def learned(name: str) -> tuple[float, float]:
    """이 부품을 물 때 더할 치우침. 최근 값들의 가운데 값이고, 몇 번 안 해 봤으면 조금만 믿는다."""
    rows = LEARNED.get(name, [])[-LEARN_N:]
    if not rows:
        return 0.0, 0.0
    x, y = np.median(np.array(rows, float), axis=0) * len(rows) / (len(rows) + 1)
    return float(x), float(y)


def twist(name: str) -> float:
    """이 부품이 물리면서 늘 돌아가는 각도(°). 이만큼 미리 반대로 돌린다.

    돌아가는 각도가 매번 들쭉날쭉한 부품은 미리 돌리면 오히려 나빠진다. 지난 기록에서 하나씩 빼고 맞혀 봐서 오차가 0.3° 넘게 줄 때만 쓴다."""
    rows = LEARNED.get(name + "/turn", [])[-8:]
    if len(rows) < 4:
        return 0.0

    def usual(r: list) -> float:
        return float(np.median(r)) * len(r) / (len(r) + 1)

    after = np.mean([abs(v - usual(rows[:k] + rows[k + 1:])) for k, v in enumerate(rows)])
    return float(np.clip(usual(rows), -3, 3)) if after < np.mean(np.abs(rows)) - 0.3 else 0.0


def learn_twist(name: str, job: dict, error: float) -> None:
    if abs(error) < 8:  # 더 크면 놓다가 걸렸거나 사람이 건드린 것이다
        LEARNED[name + "/turn"] = [*LEARNED.get(name + "/turn", []), round(error + job["twist"], 2)][-20:]


def learn(part: dict, job: dict, rz: float, want: tuple[float, float], offset: tuple[float, float]) -> None:
    """물었다 놓인 부품은 세 손가락의 진짜 가운데에 있다. 계산한 자리(want)와 견줘 다음에 고칠 양을 배운다."""
    try:
        (x, y), _, _ = touch(part, job["tip_up"], rz + JAW0_DEG)
    except Stop:
        return
    dx, dy, a = x + offset[0] - want[0], y + offset[1] - want[1], math.radians(rz)
    off = math.hypot(dx, dy)
    if off > LEARN_MAX_MM:
        return
    row = [round(job["learned"][0] + math.cos(a) * dx + math.sin(a) * dy, 2), round(job["learned"][1] - math.sin(a) * dx + math.cos(a) * dy, 2)]
    LEARNED[part["name"]] = [*LEARNED.get(part["name"], []), row][-20:]
    (HERE / "grip_learn.json").write_text(json.dumps(LEARNED, ensure_ascii=False), encoding="utf-8")
    print(f"  손가락 가운데가 계산과 옆으로 {off:.1f} mm 달랐습니다. 최근 {LEARN_N}번의 가운데 값으로만 옆 자리를 맞춥니다 (높이는 안 바꿈)")


GRIP_SHIFT = [0.0, 0.0]  # 손목 회전축에서 그리퍼 가운데까지 치우친 양(mm). 손목이 0°일 때의 X, Y. grip_fix.json에서 읽는다


def aim(xy: tuple[float, float], rz: float, more: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
    """그리퍼 가운데가 xy에 오게 하려면 로봇에 보낼 자리. 그리퍼가 축에서 치우쳐 있어 손목 각도마다 다르다. more는 이 부품에서 배운 치우침이다."""
    c, s, gx, gy = math.cos(math.radians(rz)), math.sin(math.radians(rz)), GRIP_SHIFT[0] + more[0], GRIP_SHIFT[1] + more[1]
    return xy[0] - c * gx + s * gy, xy[1] - s * gx - c * gy


def plan(eye: Eye, limits, part: dict, offset: tuple[float, float], keep_rz: float | None = None) -> dict:
    """손끝 높이를 바꿔 가며 계획을 세우고 점수가 가장 낮은 것을 고른다. 모든 높이가 안 되면 Stop.

    점수 = 세 턱이 닿는 거리의 차이(mm) + 손목이 도는 각도 × 0.02 + 평소 깊이에서 벗어난 mm × 0.1.
    위가 좁고 아래가 넓은 부품은 평소 깊이에서 못 잡아도 더 깊은 곳에서 잡을 수 있다. keep_rz를 주면 그 손목 각도를 그대로 쓴다.
    """
    if part["name"] == "unknown":
        return plan_unknown(eye, limits, part, offset)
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
        rz, home_rz = job["rz"], limits.home_pose.rotation_deg[2]
        job["score"] = job["gap"] + 0.02 * (abs(rz[0] - home_rz) + abs(rz[1] - home_rz)) + 0.1 * abs(tip_up - usual)
        if best is None or job["score"] < best["score"]:
            best = job
    if best is None:
        raise why
    return best


def plan_at(eye: Eye, limits, part: dict, offset: tuple[float, float], tip_up: float, keep_rz: float | None) -> dict:
    """손끝 높이 하나에서 집는 자세, 놓는 자세와 경유점. 하나라도 위험하면 Stop. 로봇은 움직이지 않는다."""
    turn = turn_deg(part["deg"], TARGET_DEG[part["name"]], PARTS[part["name"]][1])  # 짧은 쪽으로 돈다. +는 반시계
    slip = 0.0 if part.get("reveal") else twist(part["name"])
    if part.get("reveal"):
        turn = part["reveal"]
    turn -= slip
    if part["body"] - tip_up < 5:
        raise Stop(f"몸통 높이 {part['body']:.0f} mm, 맨 위 {part['top']:.0f} mm라 5 mm 이상 깊게 잡을 수 없습니다.")
    rx, ry, _ = limits.tool_rotation_deg
    home_rz = limits.home_pose.rotation_deg[2]

    # 집을 때와 놓을 때 손목이 홈에서 가장 덜 도는 각도
    picks = [home_rz + turn_deg(home_rz, part["deg"] + j - JAW0_DEG + turn / 2) - turn / 2 for j in jaw_choices(part, tip_up)]
    if len(part.get("others", ())):  # 옆 물건에 턱이 닿는 각도는 뺀다
        def free(rz: float, room: float) -> bool:
            try:
                grip, radius, _ = touch(part, tip_up, rz + JAW0_DEG)
            except Stop:
                return False
            return not blocked(part["others"], grip, rz + JAW0_DEG, radius, tip_up, room) and not (part.get("reveal") and blocked(part["others"], grip, rz + part["reveal"] + JAW0_DEG, radius, tip_up, room))

        every = picks if keep_rz is None else [keep_rz]
        if keep_rz is None and is_round(part):  # 둥근 부품은 어느 각도로 물어도 거의 안 돌아가므로, 고른 각도가 막히면 다른 각도도 본다
            wide = [home_rz + turn_deg(home_rz, part["deg"] + j - JAW0_DEG + turn / 2) - turn / 2 for j in jaw_choices(part, tip_up, True)]
        else:
            wide = []
        picks = [rz for rz in every if free(rz, 5.0)] or [rz for rz in every if free(rz, 2.0)] or [rz for rz in wide if free(rz, 2.0)]  # 넉넉한 각도가 없으면 2 mm까지 붙는 것도 쓴다
        if not picks:
            raise Stop("옆 물건이 가까워 손가락이 들어갈 자리가 없습니다. 부품 사이를 띄우세요.")
    rz_pick = keep_rz if keep_rz is not None else min(picks, key=lambda rz: max(abs(rz - home_rz), abs(rz + turn - home_rz)))
    rz_place = rz_pick + turn
    if not all(WRIST_DEG[0] <= rz <= WRIST_DEG[1] for rz in (rz_pick, rz_place)):
        raise Stop("손목이 도는 범위를 벗어납니다. 부품을 조금 돌려 놓고 다시 하세요.")

    (gx, gy), radius, gap = touch(part, tip_up, rz_pick + JAW0_DEG)
    # 비켜 잡은 만큼 놓을 때도 비켜야 부품 가운데가 놓을 자리에 온다. 부품과 함께 turn만큼 돈다
    dx, dy, a = gx - part["x"], gy - part["y"], math.radians(turn)
    place = PLACE_XY[0] + dx * math.cos(a) - dy * math.sin(a), PLACE_XY[1] + dx * math.sin(a) + dy * math.cos(a)
    put, more = place, learned(part["name"])
    if part.get("reveal"):  # 제자리에서 돌린다
        place = part["x"] + offset[0] - dx, part["y"] + offset[1] - dy
        put = place
    if part["name"] == "unknown":
        put = BASKET["box"]["x"], BASKET["box"]["y"]
        place = put
    elif not part.get("reveal") and blocked(part.get("others", np.empty((0, 3))), PLACE_XY, rz_place + JAW0_DEG, radius, tip_up, 3.0):
        raise Stop("놓는 자리 옆 칸의 물건에 손가락이 닿습니다. 그 물건부터 집거나 옮기세요.")
    pick, place = aim((gx + offset[0], gy + offset[1]), rz_pick, more), aim(place, rz_place, more)
    z_pick = eye.under(part["x"], part["y"]) + tip_up
    z_place = place_z(eye, offset) + tip_up + PLACE_GAP
    if SAFE_Z < max(z_pick, z_place if part["name"] != "unknown" else z_pick) + 30:
        raise Stop(f"SAFE_Z가 낮습니다. {max(z_pick, z_place) + 30:.0f} 이상으로 올리세요.")

    if part.get("reveal"):
        z_place = z_pick + PLACE_GAP
    if part["name"] == "unknown":
        fill = part["fill"]
        z_place = eye.floor_z(*put) + fill + tip_up + (basket.RIM_GAP if fill > 3 else PLACE_GAP)  # 물건 바닥이 바구니 윗면이나 쌓인 것보다 위에 오게
        if z_place > SAFE_Z or part["top"] > basket.TOP_MAX:
            raise Stop("바구니가 가득 찼거나 높아서 넣을 수 없습니다. 비워 주세요.")

    def at(xy, z, rz):
        return robot_io.Pose(xy[0], xy[1], z, (rx, ry, rz))

    in_place = part["name"] != "unknown" and not part.get("reveal") and math.dist(pick, place) < 15 and abs(turn) < 20  # 놓은 자리에서 조금만 다시 맞춘다
    carry = min(SAFE_Z, max(z_pick, z_place) + FIX_LIFT_MM) if in_place else SAFE_Z
    steps = [("부품 위로", at(pick, SAFE_Z, rz_pick), TRAVEL_MM_S), ("집으러 내려가기", at(pick, z_pick, rz_pick), NEAR_MM_S), ("닫기", None, 0),
             ("들기", at(pick, carry, rz_pick), TRAVEL_MM_S), ("돌리면서 옮기기", at(place, carry, rz_place), TRAVEL_MM_S),
             ("놓으러 내려가기", at(place, z_place, rz_place), NEAR_MM_S), ("열기", None, 0), ("올라오기", at(place, SAFE_Z, rz_place), TRAVEL_MM_S)]
    if part["name"] == "unknown":
        steps = [("바구니로 옮기기" if n == "돌리면서 옮기기" else "바구니 위로 내려가기" if n == "놓으러 내려가기" else n, p, v) for n, p, v in steps]
    if abs(turn) > 90:  # 한 번에 180° 가까이 돌면 로봇이 반대로 돌 수 있다. 가운데에서 한 번 나눈다
        middle = at(((pick[0] + place[0]) / 2, (pick[1] + place[1]) / 2), SAFE_Z, (rz_pick + rz_place) / 2)
        steps.insert(4, ("돌리면서 옮기기 (절반)", middle, TRAVEL_MM_S))
    for name, pose, speed in steps:
        if pose is not None:
            try:
                robot_io.check_pose(limits, pose, speed)
            except robot_io.SafetyError as e:
                raise Stop(f"{name}: {e}") from None
    return {"steps": steps, "turn": turn, "rz": (rz_pick, rz_place), "grip": (gx, gy), "radius": radius, "gap": gap, "tip_up": tip_up, "put": put, "learned": more, "twist": slip,
            "above": SAFE_Z - z_pick + tip_up - part["top"]}


def plan_over(eye: Eye, part: dict, job: dict, offset: tuple[float, float]) -> list:
    """부품 가운데 위 OVER_MM에 그리퍼 가운데를 세우는 경유점. 여닫지 않는다."""
    x, y = aim((part["x"] + offset[0], part["y"] + offset[1]), job["rz"][0])
    low = dataclasses.replace(job["steps"][0][1], x_mm=x, y_mm=y, z_mm=eye.under(part["x"], part["y"]) + part["top"] + OVER_MM)
    high = dataclasses.replace(low, z_mm=SAFE_Z)
    return [("부품 가운데 위로", high, TRAVEL_MM_S), ("2 cm 위까지 내려가기", low, NEAR_MM_S), ("올라오기", high, NEAR_MM_S)]


def plan_center(job: dict) -> list:
    """제자리에서 물었다 놓는 경유점. 옮기지 않는다."""
    s = job["steps"]
    return [s[0], s[1], ("닫기", None, 0), ("열기", None, 0), ("올라오기", s[0][1], TRAVEL_MM_S)]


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


robot_io.HOME_SPEED_DEG_S, robot_io.HOME_ACCEL_DEG_S2 = 20.0, 60.0  # 홈으로 돌아가는 관절 속도(°/s)와 가속도. D6의 5, 10에서 올렸다
NOW = {"name": "", "halt": False}  # 지금 다루는 부품과, 사람이 그만두었는지
stop_asked = lambda: False  # 「정지」를 눌렀는가. screen.py가 바꿔 끼운다


class Halt(Exception):
    """사람이 정지를 누르고 그만두었다."""


def go_home(robot, limits) -> None:
    """홈으로 간다. 관절로 바로 가도 손끝이 옮기는 높이 아래로 안 내려가는지 로봇 모델로 보고, 괜찮으면 위로 올리는 이동을 건너뛴다.

    손끝이 robot.json의 속도 상한을 넘지 않는 만큼만 평소(20°/s)보다 빨리 돈다. 확인할 수 없으면 D6의 move_home을 그대로 쓴다."""
    if robot_io.at_home(robot, limits):
        return
    now, home = np.array(robot.joints_deg(), float), np.array(limits.home_joints_deg, float)
    if np.isfinite(now).all():
        dh = robot_view.load_dh()
        tips = np.array([(f := robot_view.link_frames(dh, now + (home - now) * k / 40)[6])[:3, 3] + f[:3, 2] * FINGER_MM for k in range(41)])
        lead, far = float(np.abs(home - now).max()), float(np.linalg.norm(np.diff(tips, axis=0), axis=1).max()) * 40
        (x0, x1), (y0, y1), _ = limits.workspace_mm
        inside = (tips[:, 0] > x0 - 5).all() and (tips[:, 0] < x1 + 5).all() and (tips[:, 1] > y0 - 5).all() and (tips[:, 1] < y1 + 5).all()
        if tips[:, 2].min() > SAFE_Z - 3 and inside:
            usual = robot_io.HOME_SPEED_DEG_S
            robot_io.HOME_SPEED_DEG_S = min(TURN_DEG_S, max(usual, limits.speed_max_mm_s * lead / max(far, 1.0)))
            try:
                robot_io.move_joints(robot, limits, limits.home_joints_deg, robot_io.HOME_SPEED_DEG_S)
            finally:
                robot_io.HOME_SPEED_DEG_S = usual
            return
    robot_io.move_home(robot, limits)


def pieces(start, pose, speed: float, top: float = 1e9) -> list:
    """긴 직선 이동을 STOP_EVERY_S쯤 걸리는 토막으로 나눈다. 같은 직선 위의 점들이라 지나는 길은 같다. top(작업 범위 맨 위)보다 높은 곳에서는 멈춰 서지 않는다."""
    a, b = np.array([start.x_mm, start.y_mm, start.z_mm, start.rotation_deg[2]]), np.array([pose.x_mm, pose.y_mm, pose.z_mm, pose.rotation_deg[2]])
    n = max(1, math.ceil(math.dist(a[:3], b[:3]) / speed / STOP_EVERY_S - 0.25))
    middle = [a + (b - a) * k / n for k in range(1, n)]
    return [robot_io.Pose(float(p[0]), float(p[1]), float(p[2]), (*pose.rotation_deg[:2], float(p[3]))) for p in middle if p[2] < top] + [pose]


def close_grip(robot, gripper) -> None:
    """닫기 신호. DO는 하나씩 켜져서, 두 개를 켜는 번호는 앞엣것만 켜진 순간이 0.4초쯤 있다.

    파지 5번(고정자)은 입력 2와 3인데 2부터 켜면 그 순간이 「대기 2」라서 안 닫힐 수 있다(12/30, 내려갔다가 그냥 올라왔다). 닫는 쪽인 3부터 켠다."""
    if getattr(gripper, "_grip", None) == gripper_io.GRIP_SIGNALS[5] and gripper._now != list(gripper._grip):
        gripper._send((0, 0, 1, 0))
        robot.set_do(gripper._dos[1], 1)
        gripper._now[1] = 1
    else:
        gripper.grip()


def run(robot, limits, gripper, steps: list, real: bool, ask, world=None, ask_at: int = 1) -> bool:
    """끝까지 하면 True. 사람이 높이나 턱 방향이 다르다고 하면 내려가지 않고 False.

    「정지」를 누르면 가던 토막만 끝내고 서서 묻는다. 그만두면 빈손일 때는 바로 위로 올리고, 부품을 들고 있을 때는 놓을 자리에 내려놓은 뒤 끝내며 NOW["halt"]를 켠다."""
    holding, tip, at = False, None, robot_io.to_tip(limits, limits.home_pose)

    def check_stop() -> None:
        if NOW["halt"] or not stop_asked():
            return
        print("\n정지했습니다.")
        if input(f"정지했습니다. {'부품을 들고 있습니다. ' if holding else ''}이어서 하려면 Enter, 그만하려면 q > ").strip().lower() == "q":
            NOW["halt"] = True
            if not holding:
                raise Halt

    try:
        for i, (name, pose, speed) in enumerate(steps, 1):
            check_stop()
            print(f"  {i}. {name}")
            if pose is not None:
                for k, part_way in enumerate(pieces(at, pose, speed, limits.workspace_mm[2][1])):
                    if k:
                        check_stop()
                    robot_io.move_to(robot, limits, part_way, speed)
                    at = part_way
                tip = pose
                if i == ask_at and ask and not ask():
                    return False
                continue
            close = name == "닫기"
            holding = True  # 신호를 보내다 멈춰도 잡고 있다고 본다
            (close_grip(robot, gripper) if close else gripper.release())
            if real:
                time.sleep(CLOSE_WAIT_S.get(NOW["name"], CLOSE_WAIT_ELSE) if close else OPEN_WAIT_S[0])
                if not close:  # 열기 신호를 놓친 적이 있다(12/29). 한 번 더 껐다 켠다. 이미 열렸으면 움직이지 않는다
                    for k, on in enumerate(gripper._now):  # 켜 둔 것만 껐다 켠다. 신호 하나에 0.4초쯤 걸린다
                        if on != 0:
                            robot.set_do(gripper._dos[k], 0)
                            gripper._now[k] = 0
                    time.sleep(gripper_io.DO_OFF_HOLD_S)
                    gripper.release()
                    time.sleep(OPEN_WAIT_S[1])
            else:
                (world.grip if close else world.release)(tip)
            holding = close
        return True
    except Halt:
        if at.z_mm < SAFE_Z:
            print("  그만두고 위로 올리기")
            robot_io.move_to(robot, limits, dataclasses.replace(at, z_mm=SAFE_Z), NEAR_MM_S)
        return True
    except (robot_io.SafetyError, KeyboardInterrupt) as e:
        more = " 그리퍼가 부품을 잡고 있을 수 있습니다. 펜던트로 내린 뒤 여세요." if holding else ""
        raise Stop(f"움직이다 멈췄습니다: {e}.{more}") from None


# ===== 6. 확인 (check) =====

def place_seen(eye: Eye) -> bool:
    """놓는 자리에 놓인 부품이 사진에 다 보이는가."""
    z = eye.floor_z(*PLACE_XY)
    for k in range(12):
        x, y = PLACE_XY[0] + 30 * math.cos(k * math.pi / 6), PLACE_XY[1] + 30 * math.sin(k * math.pi / 6)
        for up in (0, 35):
            u, v = eye.to_pixel(x, y, z + up)
            if not (4 <= u < eye.blind.shape[1] - 4 and 4 <= v < eye.blind.shape[0] - 4) or eye.blind[int(v), int(u)]:
                return False
    return True


def place_z(eye: Eye, offset: tuple[float, float]) -> float:
    """놓는 자리의 높이. 안 보이면 작업대 면에 BELT_UP_MM을 더한다."""
    x, y = PLACE_XY[0] - offset[0], PLACE_XY[1] - offset[1]
    return eye.table_z(x, y) if place_seen(eye) else eye.floor_z(x, y) + BELT_UP_MM


def save_unseen(shot: tuple | None, eye: Eye, part: dict, real: bool) -> str:
    """놓은 자리가 안 보일 때. 집은 자리가 비었는지만 본다. 놓은 각도는 재지 못한다."""
    t = part["thing"]
    left = shot is None or any(math.dist((q["x"], q["y"]), (t["x"], t["y"])) < 40 for q in eye.find(shot[1]))
    result = "못 집음" if left else ""
    if real:
        keep_shot(shot, part["name"], "missed" if left else "gone")
    print(f"\n확인: {'부품이 그 자리에 그대로 있습니다. 못 집었습니다' if left else '집은 자리가 비었습니다. 놓은 각도는 카메라에 안 보여 재지 않습니다'}")
    return result


def check_placed(eye: Eye, name: str, depth: np.ndarray, offset: tuple[float, float], refs: dict | None = None) -> dict:
    """놓은 자리의 부품을 다시 재서 목표와 몇 도, 몇 mm 다른지. 못 재면 이유만 돌려준다."""
    spot = PLACE_XY[0] - offset[0], PLACE_XY[1] - offset[1]
    try:
        things = eye.find(depth)
        near = [t for t in things if math.dist((t["x"], t["y"]), spot) < 50]
        if len(near) != 1:
            return {"why": "놓을 자리에서 부품을 찾지 못함"}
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
            w.writerow(["시각", "장비", "부품", "다시 맞춘 횟수", "놓기 전 각도(로봇 기준)", "돌린 각도", "집을 때 손목", "놓을 때 손목", "오차"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "실제" if real else "연습", name, attempt, round(before, 2), round(job["turn"], 1), round(job["rz"][0], 1), round(job["rz"][1], 1), found.get("error", "")])


def save_squeeze(name: str, real: bool, before: dict, after: dict, job: dict) -> None:
    """제자리에서 한 번 물었을 때 부품이 얼마나 밀리고 돌았는지. 파지 방법을 비교하는 자료다."""
    moved, turned = math.dist((before["x"], before["y"]), (after["x"], after["y"])), turn_deg(before["deg"], after["deg"], PARTS[name][1])
    row = {"시각": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "장비": "실제" if real else "연습", "부품": name, "부품 각도": round(shown(name, before["deg"]), 2),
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
    row = {"시각": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "장비": "실제" if real else "연습", "부품": name, "놓기 전 각도": round(shown(name, part["deg"]), 2),
           "목표 각도": round(shown(name, TARGET_DEG[name]), 2), "돌린 각도": round(job["turn"], 1), "비켜 집은 거리_mm": round(math.dist(job["grip"], (part["x"], part["y"])), 1),
           "놓은 각도": round(shown(name, found["deg"]), 2) if "deg" in found else "", "오차": found.get("error", ""), "자리 차이_mm": found.get("mm", ""), "이유": found["why"]}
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
        print(f"\n확인: 놓은 각도 {shown(name, found['deg']):.1f}°, 목표와 {found['error']:+.1f}° 차이, 자리 {found['mm']:.0f} mm 차이")
    e = [x for x in RESULTS if x != ""]
    if e:
        print(f"  지금까지 {len(RESULTS)}번 중 {len(e)}번 잼. 오차 크기 평균 {sum(map(abs, e)) / len(e):.1f}°, 가장 큰 오차 {max(map(abs, e)):.1f}°, 한쪽 쏠림 {sum(e) / len(e):+.1f}°, ±2° 안 {sum(abs(x) <= 2 for x in e)}번")
    print(f"  기록: {path}")


def save_basket(shot: tuple | None, eye: Eye, part: dict, real: bool) -> str:
    """모르는 물건이 있던 자리가 비었는지 보고 captures/basket_log.csv에 한 줄 남긴다. 안 집혔으면 그 자리를 적어 둔다."""
    left = shot is None or any(math.dist((t["x"], t["y"]), (part["thing"]["x"], part["thing"]["y"])) < 40 and not basket.holds(BASKET["box"], t) for t in eye.find(shot[1]))
    result = "못 집음" if left else "바구니에 넣음"
    if left:
        BASKET["missed"].append((part["thing"]["x"], part["thing"]["y"]))
    elif real:
        keep_shot(shot, "unknown", "basket")
    t = part["thing"]
    path = HERE / "captures" / "basket_log.csv"
    path.parent.mkdir(exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["시각", "장비", "X", "Y", "가로_mm", "세로_mm", "높이_mm", "가장 닮은 부품", "차이", "결과"])
        like = min(part["table"], key=part["table"].get)
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "실제" if real else "연습", round(part["x"], 1), round(part["y"], 1), round(float(np.ptp(t["px"])), 1), round(float(np.ptp(t["py"])), 1), round(part["top"], 1), like, part["table"][like], result])
    print(f"\n확인: 모르는 물건을 {result}\n  기록: {path}")
    return result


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


def cross(image: np.ndarray, at: tuple[int, int], bgr: tuple = (40, 40, 230)) -> None:
    """물체의 중심점에 십자를 그린다. 밝은 부품 위에서도 어두운 부품 위에서도 보이게 흰 테두리를 두른다."""
    for color, wide, arm in (((255, 255, 255), 9, 30), (bgr, 4, 27)):
        cv2.line(image, (at[0] - arm, at[1]), (at[0] + arm, at[1]), color, wide, cv2.LINE_AA)
        cv2.line(image, (at[0], at[1] - arm), (at[0], at[1] + arm), color, wide, cv2.LINE_AA)


def save_photo(color: np.ndarray, eye: Eye, part: dict, job: dict) -> Path:
    """부품 방향(빨강), 목표 방향(흰색), 턱 자리(노랑)를 그린다."""
    out, z = color.copy(), eye.under(part["x"], part["y"]) + part["body"]

    def px(x, y):
        return eye.to_pixel(x, y, z)

    for deg, bgr, wide in ((TARGET_DEG[part["name"]], (255, 255, 255), 8), (part["deg"], (40, 40, 230), 4)):
        if part["name"] == "unknown" or part.get("reveal"):  # 앞을 모른다
            break
        a = math.radians(deg)
        cv2.arrowedLine(out, px(part["x"], part["y"]), px(part["x"] + 40 * math.cos(a), part["y"] + 40 * math.sin(a)), bgr, wide, cv2.LINE_AA)
    for k in range(3):
        a = math.radians(job["rz"][0] + JAW0_DEG + 120 * k)
        u, v, (gx, gy), r = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a)), job["grip"], job["radius"]
        box = [px(gx + (r + d) * u[0] + w * v[0], gy + (r + d) * u[1] + w * v[1]) for d, w in ((0, -7), (JAW_T, -7), (JAW_T, 7), (0, 7))]
        cv2.polylines(out, [np.array(box, np.int32)], True, (0, 215, 255), 4, cv2.LINE_AA)
    cross(out, px(*job.get("center", (part["x"], part["y"]))))  # 부품의 가운데. 모르는 물건은 짐작한 무게중심
    path = HERE / "captures" / "pick_align.png"
    path.parent.mkdir(exist_ok=True)
    cv2.imencode(".png", out)[1].tofile(path)
    return path


def side(turn: float) -> str:
    return f"{'반시계' if turn > 0 else '시계'}로 {abs(turn):.1f}°"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    real, names = "real" in args, [a for a in args if a in PARTS and a != "unknown"]
    auto = "auto" in args
    if (len(names) != 1 and not (auto and not names)) or any(a not in (*PARTS, "auto", "real", "check", "twice", "over", "center") and not a.startswith("deg=") for a in args):
        raise SystemExit(__doc__)
    refs = anypart.load_refs() if auto else None
    if auto and not refs:
        raise SystemExit("refs 폴더에 부품이 없습니다. new_part.py로 먼저 등록하세요.")
    name = names[0] if names else "hub"  # auto면 사진을 보고 바뀐다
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
        keep = HERE / "grip_learn.json"
        LEARNED.clear()
        LEARNED.update(json.loads(keep.read_text(encoding="utf-8")) if keep.exists() and "center" not in args else {})
    eye = Eye(CODE, fix)
    blind = "check" in args and not place_seen(eye)
    if blind:
        args.remove("check")
        print("놓는 자리가 카메라에 안 보입니다. 좌표로 놓고, 놓은 뒤 각도는 재지 않습니다")
    BASKET.update(box=basket.load() if auto else None, missed=[], turned=[])
    if BASKET["box"]:
        GRIP_PRESET["unknown"] = BASKET["box"]["preset"]
        print(f"모르는 물건은 바구니(X {BASKET['box']['x']:.0f} Y {BASKET['box']['y']:.0f})에 넣습니다. 파지 {GRIP_PRESET['unknown']}번")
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
            world.items = [{"kind": SIM_KIND[name], "x": SUPPLY_XY[0], "y": SUPPLY_XY[1], "deg": deg + FRONT_DEG, "slip": [0.0]}]
            if auto and "unknown" in args:  # 바구니 연습
                world.items = [{"kind": "unknown", "x": SUPPLY_XY[0], "y": SUPPLY_XY[1], "deg": 30.0, "slip": [0.0]}]
            elif auto and not names:  # 이름을 안 적으면 세 부품을 함께 놓는다
                world.items = [{"kind": SIM_KIND[n], "x": x, "y": y, "deg": deg + turn + FRONT_DEG, "slip": [0.0]} for n, x, y, turn in (("motor", 330.0, -190.0, 100.0), ("stator", 240.0, -130.0, 0.0), ("hub", 240.0, -225.0, 50.0))]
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
                keep_shot(shot, "none", "refused")  # 왜 못 집었는지 나중에 볼 수 있게 남긴다
                print("움직이지 않았습니다:", e)
                if input("고친 뒤 Enter, 끝내려면 q > ").strip().lower() == "q":
                    break
                continue
            NOW["name"], NOW["halt"] = name, False
            if real and eye.lean > 0.2:
                print(f"카메라가 처음보다 {eye.lean:.1f}° 기울어 있어 그만큼 고쳐 계산합니다")
            if eye.tray_mm:
                print(f"트레이 두께 {eye.tray_mm:.1f} mm를 재서 뺐습니다")
            if real and not over:
                keep_shot(shot, name, "before")
            photo = save_photo(shot[0], eye, part, job)
            print(f"\n모르는 물건: X {part['x']:.0f} Y {part['y']:.0f}. 무게중심(짐작)에서 {job['far']:.0f} mm 떨어진 곳을 잡아 바구니에 넣습니다" if name == "unknown" else f"\n{PARTS[name][0]}: X {part['x']:.0f} Y {part['y']:.0f}. 앞이 가려져 있어, 제자리에서 {part['reveal']:.0f}° 돌려 놓고 다시 봅니다" if part.get("reveal") else f"\n{PARTS[name][0]}: X {part['x']:.0f} Y {part['y']:.0f}, 지금 {shown(name, part['deg']):.1f}° → {side(job['turn'])} 돌려 {shown(name, TARGET_DEG[name]):.0f}°로 놓기" if not over else f"\n{PARTS[name][0]} 가운데: X {part['x']:.0f} Y {part['y']:.0f}. 집지 않고 그 위에 섭니다")
            print(f"  몸통 높이 {part['body']:.0f} mm, 턱이 닿는 지름 {job['radius'] * 2:.0f} mm, 닿는 거리 차이 {job['gap']:.1f} mm, 손끝 높이 {job['tip_up']:.0f} mm, 손목 {job['rz'][0]:.0f}° → {job['rz'][1]:.0f}°\n  사진: {photo}")

            def measured() -> bool:
                print(f"\n  멈췄습니다. 손가락 끝이 부품 맨 위에서 약 {job['above'] / 10:.0f} cm 위여야 하고, 턱 방향이 사진의 노란 네모와 같아야 합니다.")
                return input("  맞으면 손을 빼고 y, 아니면 Enter (홈으로 돌아갑니다) > ").strip().lower() == "y"

            print(f"  펜던트 TCP {tcp:.0f} mm, 코드가 더하는 길이 {limits.tool_offset_mm:.0f} mm")
            if real:
                if hasattr(os, "startfile"):
                    os.startfile(photo)
                if input("사진이 맞고, 비상정지 옆에 사람이 있고, 작업대에 손이 없으면 Enter (끝내려면 q) > ").strip():  # Enter만 눌러야 움직인다
                    break
            opened = getattr(gripper, "_now", None) == list(gripper_io.WAIT_SIGNALS[WAIT_PRESET])
            gripper.release()  # 내려가기 전에 다 벌린다. 방금 벌렸으면 신호도 보내지 않고 기다리지도 않는다
            if real and not opened:
                time.sleep(gripper_io.GRIP_WAIT_S)
            if over:
                run(robot, limits, gripper, job["steps"], real, (lambda: input("\n  멈췄습니다. 그리퍼 가운데와 부품 가운데가 어느 쪽으로 몇 mm 다른지 보세요. 다 봤으면 손을 빼고 Enter > ") is not None) if real else None, world, ask_at=2)
                go_home(robot, limits)
                if not real or input("\n부품을 다른 자리에 놓고 Enter, 끝내려면 q > ").strip().lower() == "q":
                    break
                continue
            asking = measured if real and (first or name == "unknown" and not NOW.get("tried")) else None  # 모르는 물건을 처음 집을 때도 한 번 확인받는다
            if name == "unknown":
                done = run(robot, limits, gripper, job["steps"], real, asking, world)
                go_home(robot, limits)
                if not done:
                    raise Stop("높이나 턱 방향이 달라 집지 않고 홈으로 돌아왔습니다.")
                first, NOW["tried"] = False, True
                if not NOW["halt"]:
                    shot = scene.capture(camera) if real else world.shoot()
                    save_basket(shot, eye, part, real)
                if not real or input("\n끝났습니다. 남은 물건이 있으면 이어서 합니다. Enter, 끝내려면 q > ").strip().lower() == "q":
                    break
                continue
            if part.get("reveal"):
                done = run(robot, limits, gripper, job["steps"], real, asking, world)
                go_home(robot, limits)
                if not done:
                    raise Stop("높이나 턱 방향이 달라 집지 않고 홈으로 돌아왔습니다.")
                first = False
                BASKET["turned"].append((part["thing"]["x"], part["thing"]["y"]))
                if NOW["halt"] and input("\n끝났습니다. 그만뒀습니다. 다시 하려면 Enter, 끝내려면 q > ").strip().lower() == "q":
                    break
                continue
            again = not center and not is_round(part) and "check" not in args  # 놓은 뒤 확인하고 다시 맞추므로, 미리 물었다 놓고 홈까지 다녀오지 않는다
            if again and "twice" not in args:
                print("  둥글지 않은 부품이라 한 번 물었다 놓고 다시 찍은 뒤 집습니다")
            if again or ("twice" in args and not center):
                if not run(robot, limits, gripper, check_arm(limits, robot.joints_deg(), plan_center(job), FINGER_MM), real, asking, world):
                    go_home(robot, limits)
                    raise Stop("높이나 턱 방향이 달라 집지 않고 홈으로 돌아왔습니다.")
                go_home(robot, limits)
                if NOW["halt"]:
                    if input("\n끝났습니다. 그만뒀습니다. 다시 하려면 Enter, 끝내려면 q > ").strip().lower() == "q":
                        break
                    continue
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
                if real:
                    learn(now, job, job["rz"][0], (job["grip"][0] + offset[0], job["grip"][1] + offset[1]), offset)
                part, job = now, plan(eye, limits, now, offset, job["rz"][0])  # 같은 손목 각도로 물어야 다시 밀리지 않는다
                job["steps"], asking = check_arm(limits, robot.joints_deg(), job["steps"], FINGER_MM), None
                if real and input("작업대에 손이 없으면 Enter, 끝내려면 q > ").strip():
                    break
            done = run(robot, limits, gripper, job["steps"], real, asking, world)
            go_home(robot, limits)
            if not done:
                raise Stop("높이나 턱 방향이 달라 집지 않고 홈으로 돌아왔습니다. 잰 높이를 적어 두고 원인을 찾은 뒤 다시 하세요.")
            first = False
            if NOW["halt"]:
                if input("\n끝났습니다. 그만뒀습니다. 다시 하려면 Enter, 끝내려면 q > ").strip().lower() == "q":
                    break
                continue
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
                    (HERE / "grip_learn.json").unlink(missing_ok=True)  # 가운데를 새로 맞췄으니 부품마다 배운 것도 처음부터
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
                    if real and not found["why"]:
                        learn_twist(name, job, found["error"])
                        learn(found["part"], job, job["rz"][1], job["put"], offset)
                    if found["why"] or abs(found["error"]) <= FIX_OVER_DEG or attempt == FIX_MAX:
                        break
                    if attempt and abs(found["error"]) > abs(before) - 0.3:
                        print("\n다시 집어도 나아지지 않아 여기서 멈춥니다")
                        break
                    before = found["error"]
                    print(f"\n{abs(found['error']):.1f}° 틀어져서 놓은 자리에서 다시 맞춥니다 ({attempt + 1}/{FIX_MAX})")
                    part = found["part"]
                    job = plan(eye, limits, part, offset)
                    job["steps"] = check_arm(limits, robot.joints_deg(), job["steps"], FINGER_MM)
                    if real and input("작업대에 손이 없으면 Enter, 그만두려면 q > ").strip():
                        quit_now = True
                        break
                    run(robot, limits, gripper, job["steps"], real, None, world)
                    go_home(robot, limits)
                    if NOW["halt"]:
                        break
                if quit_now:
                    break
            if blind and not center:
                save_unseen(scene.capture(camera) if real else world.shoot(), eye, part, real)
            if not real:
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
