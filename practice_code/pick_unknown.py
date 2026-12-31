"""미등록 부품 전용 파지. python pick_unknown.py demo | plan | real [over]"""
import dataclasses
import importlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from part_angle import PARTS, CannotMeasure, Eye, heights, measure, turn_deg

HERE = Path(__file__).resolve().parent


def find_lab_code():
    """환경변수 또는 현재 프로젝트 주변의 팀 공용 코드를 찾는다."""
    configured = os.environ.get("VISION_LAB_CODE")
    candidates = [Path(configured).expanduser()] if configured else [
        folder / "vision-ai-robot-lab" / "code"
        for folder in (HERE, *HERE.parents)
    ]
    required = ("D3/robot_view.py", "D5/1_capture_scene.py",
                "D6/robot_io.py", "D8/gripper_io.py")
    for candidate in candidates:
        if all((candidate / name).is_file() for name in required):
            return candidate.resolve()
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise SystemExit(f"팀 공용 코드(D3/D5/D6/D8)를 찾지 못했습니다. "
                     f"VISION_LAB_CODE에 code 폴더를 지정하세요. 확인 경로: {searched}")


CODE = find_lab_code()
# Git worktree에서는 .git이 파일이다.
PROJECT = next((folder for folder in HERE.parents if (folder / ".git").exists()),
               HERE.parent)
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
        if hasattr(scene, "connect_saved"):
            return scene, scene.connect_saved()
        camera = scene.Camera()
        if not scene.find_and_connect(camera):
            raise SystemExit("카메라 연결에 실패했습니다. 로봇 동작을 종료합니다.")
        return scene, camera
    except ModuleNotFoundError as e:
        raise SystemExit(f"카메라 SDK가 없습니다({e.name}). 카메라를 쓰는 노트북에서 실행하세요.") from None
    finally:
        os.chdir(before)


# ===== 2. 각도 계산 =====

def capture_clearance(eye, depth, thing):
    """집을 곳 주위 2 mm 격자에 관측 수와 대상 밖 최고 Z를 기록한다."""
    x, y, z = eye.to_base(depth)
    cx, cy = thing["x"], thing["y"]
    near = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (np.abs(x - cx) < 120) & (np.abs(y - cy) < 120)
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

def show_detection(color, things):
    out = color.copy()
    mask = np.zeros(color.shape[:2], dtype=np.uint8)

    for i, t in enumerate(things, 1):
        ys, xs = t["at"]

        # 검출 영역 마스크
        mask[ys, xs] = 255

        # 검출 영역 사각형
        x1, y1 = int(xs.min()), int(ys.min())
        x2, y2 = int(xs.max()), int(ys.max())

        area = len(xs)
        height = np.median(t["h"])

        cv2.rectangle(
            out, (x1, y1), (x2, y2),
            (0, 0, 255), 3
        )

        text = f"#{i} Area:{area} H:{height:.1f}mm"

        cv2.putText(
            out, text,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 0, 255), 2
        )

        print(
            f"검출 {i}: 면적={area}px, "
            f"높이={height:.1f}mm, "
            f"X={t['x']:.1f}, Y={t['y']:.1f}"
        )

    cv2.imshow("Detection", out)
    cv2.imshow("Detection Mask", mask)
    cv2.waitKey(1)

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
    thing = things[0]
    if thing["edge"]:
        raise Stop("부품 전체가 보이지 않습니다.")
    h = thing["h"]
    if not np.all(np.isfinite(h)) or not np.any(h > 5):
        raise Stop("파지 높이를 계산할 유효한 깊이가 부족합니다.")
    body, top = heights(h)
    if name == "unknown":
        # 정렬 앱과 같은 기준으로 돌출부를 포함한 전체 높이를 구한다.
        top = float(np.percentile(h, 99.5))
    if not np.isfinite([body, top]).all() or body < 9:
        raise Stop("바닥 여유와 접촉 깊이를 확보할 수 없습니다.")
    return dict(thing=thing, name=name, x=thing["x"], y=thing["y"],
                body=body, top=top, deg=0.0)


# ===== 3. 최적 파지각 =====

def jaw_choices(part: dict, tip_up: float) -> list[float]:
    """부품 방향에서 첫 턱까지의 각도 가운데 부품이 틀어지지 않는 것들. 세 턱은 120°마다 있다."""
    name = part["name"]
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


SEARCH_SECONDS = 10.0
SEARCH_POINTS = 2000

class SearchTimeout(Exception):
    pass

def time_check(part):
    if time.monotonic() >= part.get("deadline", math.inf):
        raise SearchTimeout()

def object_axes(part):
    t = part["thing"]
    xy = np.column_stack((t["px"], t["py"]))
    center = xy.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(xy.T))
    major = vectors[:, -1]
    ratio = math.sqrt(max(values[-1], 0) / max(values[0], 1e-9))
    scale = max(math.sqrt(max(values[-1], 0)), 1.0)
    return center, major, ratio, scale


def touch_seed(part: dict, tip_up: float, jaw0: float, seed=(0., 0.), search_points=0) :
    """세 턱이 동시에 닿는 그리퍼 가운데와, 그때 가운데에서 턱까지 거리, 세 거리의 차이(최대 - 최소).

    세 턱은 같은 속도로 오므라든다. 먼저 닿는 턱이 있으면 부품이 밀리거나 돈다. 그래서 거리가 셋 다 같아지는 자리를 찾는다.
    """
    t = part["thing"]
    on = t["h"] > tip_up
    x, y = t["px"][on], t["py"][on]
    h = t["h"][on]
    if search_points and len(x) > search_points:
        idx = np.linspace(0, len(x)-1, search_points, dtype=int)
        x, y, h = x[idx], y[idx], h[idx]
    g = np.array([part["x"], part["y"]]) + np.asarray(seed)
    dirs = [np.array([math.cos(a), math.sin(a)]) for a in (math.radians(jaw0 + 120 * k) for k in range(3))]
    for _ in range(10 if search_points else 15):
        time_check(part)
        reach = []
        for u in dirs:
            along, across = (x - g[0]) * u[0] + (y - g[1]) * u[1], (y - g[1]) * u[0] - (x - g[0]) * u[1]
            lane = along[(np.abs(across) < JAW_W / 2) & (along > 0)]
            if lane.size < (8 if search_points else 50):
                raise Stop("턱이 닿을 옆면이 없습니다.")
            reach.append(float(np.partition(lane, -8)[-8]))
        mean = sum(reach) / 3
        step = sum((d - mean) * u for d, u in zip(reach, dirs)) * 2 / 3
        if np.hypot(*step) < 0.05:
            break
        if _ < (9 if search_points else 14):
            g = g + 0.6 * step
    if max(reach) - min(reach) > (2.0 if search_points else 0.6):
        raise Stop("세 턱이 동시에 닿는 자리를 찾지 못했습니다.")
    if not CLOSED_MM / 2 + 1 < mean < OPEN_MM / 2 - 6:
        raise Stop(f"예상 접촉 지름 {mean * 2:.1f} mm가 허용 범위 "
                   f"({CLOSED_MM + 2:.0f} mm 초과, {OPEN_MM - 12:.0f} mm 미만)를 벗어났습니다.")
    for u in dirs:  # 다 벌린 턱이 내려가는 길
        along, across = (x - g[0]) * u[0] + (y - g[1]) * u[1], (y - g[1]) * u[0] - (x - g[0]) * u[1]
        if ((along > OPEN_MM / 2 - 3) & (along < OPEN_MM / 2 + JAW_T + 3) & (np.abs(across) < JAW_W / 2 + 2)).any():
            raise Stop("벌린 턱이 내려가다 부품에 닿습니다.")
    widths, offsets, normals, contacts, errors = [], [], [], [], []
    cx, cy, seen, other = t["clearance"]
    for u, first in zip(dirs, reach):
        along = (x - g[0]) * u[0] + (y - g[1]) * u[1]
        across = (y - g[1]) * u[0] - (x - g[0]) * u[1]
        patch = across[(np.abs(along - first) <= 2) & (np.abs(across) <= JAW_W / 2)
                       & (h >= tip_up + 4)]
        # 접촉 폭은 점수로만 평가한다. 4 mm 미만도 후보로 허용한다.
        if patch.size == 0:
            raise Stop("턱의 접촉점을 확인할 수 없습니다.")
        width = float(np.ptp(patch))
        widths.append(width)
        offsets.append(float(np.median(patch)))
        # 높이 단면의 바깥쪽 경계를 가로 방향 구간별로 추정한다.
        # 보이지 않는 옆면의 실제 법선이 아닌 2D 근사치다.
        v = np.array([-u[1], u[0]])
        edge = []
        for b in np.linspace(-JAW_W / 2, JAW_W / 2, 8)[:-1]:
            sel = (across >= b) & (across < b + JAW_W / 7) & (np.abs(along-first) <= 5)
            if np.any(sel):
                edge.append((float(np.median(across[sel])), float(np.percentile(along[sel], 90))))
        normal = -u
        uncertainty = 0.5
        if len(edge) >= 3:
            e = np.asarray(edge)
            if np.ptp(e[:, 0]) > 1e-6:
                slope = np.polyfit(e[:, 0], e[:, 1], 1)[0]
                normal = -u + slope * v
                normal /= np.linalg.norm(normal)
                uncertainty = 0.0
        normals.append(normal)
        contacts.append(g + first*u + offsets[-1]*v)
        errors.append(1.0 - float(np.dot(-u, normal)) + uncertainty)
        # 관측 범위 확인만 유지한다. 격자 반복 계산은 하지 않는다.
        if max(abs(g[0] - cx), abs(g[1] - cy)) + math.hypot(OPEN_MM / 2 + JAW_T, JAW_W / 2) >= 120:
            raise Stop("손가락 경로가 관측 지도 밖입니다.")

    # 동일한 방사 방향 힘을 가정한 평면 회전 모멘트의 대리 지표(mm).
    center, major, ratio, scale = part["axes"] if "axes" in part else object_axes(part)
    forces = np.asarray(normals)
    net = forces.sum(axis=0)
    r = np.asarray(contacts) - center
    torque_proxy = abs(float(np.sum(r[:,0]*forces[:,1] - r[:,1]*forces[:,0])))
    stability = (2.0 * np.mean(errors) + 2.0 * np.linalg.norm(net)
                 + 2.0 * min(1.0, max(0.0, ratio-1.0)) * abs(np.dot(net, major))
                 + 2.0 * torque_proxy / scale + 1.5 * np.linalg.norm(g-center) / scale)
    return (float(g[0]), float(g[1])), mean, max(reach) - min(reach), min(widths), torque_proxy, float(stability)


def contact_cost(contact):
    center, radius, gap, width, torque, stability = contact
    return 5.0 * gap + stability + 0.1 * (JAW_W - width)


def touch(part, tip_up, jaw0, search_points=0, seeds=None):
    # 중심 보정이 다른 국소해로 수렴할 수 있으므로 여러 시작점을 비교한다.
    best, reason = None, None
    for seed in (seeds if seeds is not None else ((0, 0), (8, 0), (-8, 0), (0, 8), (0, -8),
                 (16, 0), (-16, 0), (0, 16), (0, -16))):
        try:
            candidate = touch_seed(part, tip_up, jaw0, seed, search_points)
        except Stop as exc:
            reason = exc
            continue
        if best is None or contact_cost(candidate) < contact_cost(best):
            best = candidate
    if best is None:
        raise reason or Stop("파지 후보 없음")
    return best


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

GRIP_SHIFT = [-17.0, -5.0]  # 손목 회전축에서 그리퍼 가운데까지 치우친 양(mm). 손목이 0°일 때의 X, Y. grip_fix.json에서 읽는다


def aim(xy: tuple[float, float], rz: float) -> tuple[float, float]:
    """그리퍼 가운데가 xy에 오게 하려면 로봇에 보낼 자리. 그리퍼가 축에서 치우쳐 있어 손목 각도마다 다르다."""
    c, s = math.cos(math.radians(rz)), math.sin(math.radians(rz))
    return xy[0] - c * GRIP_SHIFT[0] + s * GRIP_SHIFT[1], xy[1] - s * GRIP_SHIFT[0] - c * GRIP_SHIFT[1]


def plan(eye: Eye, limits, part: dict, offset: tuple[float, float], keep_rz: float | None = None) -> dict:
    """비등록 부품은 측정한 전체 높이의 절반에서 파지 자세를 찾는다.

    점수는 동시 접촉 오차, 회전 모멘트 대리 지표, 접촉 폭 및 깊이 편차를 비교한다.
    등록 부품은 기존 깊이와 대체 높이를 비교한다. keep_rz를 주면 그 손목 각도를 그대로 쓴다.
    """
    # 가는 축은 top에 빠질 수 있어 상위 점의 높이로 최대 하강 깊이도 제한한다.
    peak = float(np.percentile(part["thing"]["h"], 99.9))
    floor_limit = max(4.0, peak - FINGER_LONG)
    low = max(floor_limit, part["top"] - FINGER_ROOM)
    if part["name"] == "unknown":
        # 점수가 높이 목표를 바꾸지 않도록 이 단면에서만 중심과 각도를 탐색한다.
        min_z = max(limits.z_min_mm, limits.workspace_mm[2][0])
        pick_floor = eye.under(part["x"], part["y"])
        place_floor = eye.table_z(PLACE_XY[0] - offset[0], PLACE_XY[1] - offset[1])
        usual = max(low, part["top"] / 2, min_z - pick_floor, min_z - place_floor - PLACE_GAP)
        if usual > part["body"] - 5:
            raise Stop(f"허용 손끝 높이 {usual:.1f} mm에서 몸통을 5 mm 이상 잡을 수 없습니다.")
        if usual > part["top"] / 2:
            print("작업대 여유, 돌출부 또는 로봇 Z 하한에 맞춰 파지 깊이를 줄였습니다.")
        heights_mm = [usual]
        print(f"전체 높이 {part['top']:.1f} mm, 몸통 높이 {part['body']:.1f} mm, 목표 손끝 높이 {usual:.1f} mm, "
              f"맨 위에서 {part['top'] - usual:.1f} mm 하강", flush=True)
    else:
        usual = max(floor_limit, part["body"] - GRIP_DEPTH.get(part["name"], DEPTH_ELSE))
        heights_mm = [usual] + [h for h in np.arange(low, part["body"] - 4.9, 3.0) if abs(h - usual) > 1.5]
    started = time.monotonic()
    part = dict(part, deadline=started + SEARCH_SECONDS, axes=object_axes(part))
    best, why = None, None
    for i, tip_up in enumerate(heights_mm, 1):
        print(f"[파지 탐색 {i}/{len(heights_mm)}] 높이 {tip_up:.1f} mm", flush=True)
        try:
            job = plan_at(eye, limits, part, offset, float(tip_up), keep_rz)
        except SearchTimeout:
            break
        except Stop as e:
            why = why or e
            continue
        job["score"] = job["contact_score"] + 0.02 * abs(tip_up - usual)
        if best is None or job["score"] < best["score"]:
            best = job
    print(f"[파지 탐색 완료] {time.monotonic()-started:.2f}초", flush=True)
    if best is None:
        if time.monotonic() >= part["deadline"]:
            raise Stop("탐색 시간 초과: 검증된 파지 후보 없음")
        raise why or Stop("파지 후보 없음")
    return best


def plan_at(eye: Eye, limits, part: dict, offset: tuple[float, float], tip_up: float, keep_rz: float | None) -> dict:
    """손끝 높이 하나에서 집는 자세, 놓는 자세와 경유점. 하나라도 위험하면 Stop. 로봇은 움직이지 않는다."""
    turn = 0.0  # 짧은 쪽으로 돈다. +는 반시계
    if part["body"] - tip_up < 5:
        raise Stop(f"몸통 높이 {part['body']:.0f} mm, 맨 위 {part['top']:.0f} mm라 5 mm 이상 깊게 잡을 수 없습니다.")
    rx, ry, _ = limits.tool_rotation_deg
    home_rz = limits.home_pose.rotation_deg[2]

    angles = jaw_choices(part, tip_up)
    wrists = {round(home_rz + turn_deg(home_rz, part["deg"] + j + fine - JAW0_DEG + turn / 2) - turn / 2, 6)
              for j in angles for fine in (-2, -1, 0, 1, 2)}
    reason = "손목 회전 범위 안에 후보가 없습니다."
    floor_z = eye.under(part["x"], part["y"])
    part_at_height = dict(part, tip_base_z=floor_z + tip_up)
    groups = {}
    for wrist in sorted(wrists if keep_rz is None else [keep_rz]):
        if WRIST_DEG[0] <= wrist <= WRIST_DEG[1]:
            groups.setdefault(round((wrist + JAW0_DEG) % 120, 6), []).append(wrist)
    coarse = sorted(groups)[::10]
    center, major, ratio, scale = part["axes"] if "axes" in part else object_axes(part)
    axis_deg = math.degrees(math.atan2(major[1], major[0]))
    preferred = []
    if groups and ratio > 1.2:
        for target in (axis_deg+90, axis_deg-90, axis_deg+60, axis_deg-60):
            preferred.append(min(groups, key=lambda a: abs((a-target+60)%120-60)))
    coarse = list(dict.fromkeys(preferred + coarse))
    minor = np.array([-major[1], major[0]])
    shift = min(16.0, max(2.0, scale*0.5))
    seeds = [(0,0)] + [tuple(sign*shift*v) for v in (major, minor) for sign in (-1,1)]
    ranked = []
    def scan(angles):
        for angle in angles:
            try:
                time_check(part)
                c = touch(part_at_height, tip_up, angle, SEARCH_POINTS, seeds=seeds)
                ranked.append((contact_cost(c), angle, c))
            except Stop:
                continue
    scan(coarse)
    fine = {a for _, angle, _ in sorted(ranked)[:5] for a in groups if abs((a-angle+60)%120-60) <= 2}
    scan(sorted(fine-set(coarse)))
    print(f"  간이 후보 {len(ranked)}개, 원본 점군 검증", flush=True)
    jobs = []
    checked = set()
    def verify(angles):
        nonlocal reason
        for angle, seed in angles:
            time_check(part)
            checked.add(angle)
            try:
                c = touch(part_at_height, tip_up, angle, seeds=seed)
                center, radius, gap, width, torque, stability = c
                if len(part.get("others", ())) and blocked(part["others"], center, angle, radius, tip_up):
                    raise Stop("옆 부품에 손가락이 닿습니다.")
                for wrist in groups[angle]:
                    try:
                        jobs.append(build_job(eye, limits, part, offset, tip_up, (contact_cost(c), wrist, wrist, center, radius, gap, width, torque)))
                    except Stop as exc:
                        reason = str(exc)
            except Stop as exc:
                reason = str(exc)
    try:
        sampled = [(angle, [(c[0][0] - part["x"], c[0][1] - part["y"])])
                   for _, angle, c in sorted(ranked)]
        verify(sampled[:5])
        if not jobs and not ("Z " in reason and "최저 허용 높이" in reason):
            print("  추가 원본 검증", flush=True)
            verify([(a, [(0, 0)]) for a in coarse if a not in checked])
            if not jobs:
                verify(sampled[5:])
    except SearchTimeout:
        if not jobs:
            raise

    if not jobs:
        raise Stop(reason)
    return min(jobs, key=lambda j: j["contact_score"])


def build_job(eye, limits, part, offset, tip_up, best):
    turn = 0.0
    rx, ry, _ = limits.tool_rotation_deg
    score, rz_pick, rz_place, (gx, gy), radius, gap, width, torque = best
    # 비켜 잡은 만큼 놓을 때도 비켜야 부품 가운데가 놓을 자리에 온다. 부품과 함께 turn만큼 돈다
    dx, dy, a = gx - part["x"], gy - part["y"], math.radians(turn)
    place = PLACE_XY[0] + dx * math.cos(a) - dy * math.sin(a), PLACE_XY[1] + dx * math.sin(a) + dy * math.cos(a)
    pick, place = aim((gx + offset[0], gy + offset[1]), rz_pick), aim(place, rz_place)
    z_pick = eye.under(part["x"], part["y"]) + tip_up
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
    return {"steps": steps, "contact_score": score, "torque_proxy": torque, "width": width, "turn": turn, "rz": (rz_pick, rz_place), "grip": (gx, gy), "radius": radius, "gap": gap, "tip_up": tip_up,
            "above": SAFE_Z - z_pick + tip_up - part["top"]}


def plan_over(eye: Eye, part: dict, job: dict, offset: tuple[float, float]) -> list:
    """최적 파지 중심 위 OVER_MM에 그리퍼를 세우는 경유점. 여닫지 않는다."""
    gx, gy = job["grip"]
    x, y = aim((gx + offset[0], gy + offset[1]), job["rz"][0])
    low = dataclasses.replace(job["steps"][0][1], x_mm=x, y_mm=y, z_mm=eye.under(part["x"], part["y"]) + part["top"] + OVER_MM)
    if low.z_mm > SAFE_Z:
        raise Stop("SAFE_Z가 상부 접근 높이보다 낮습니다.")
    high = dataclasses.replace(low, z_mm=SAFE_Z)
    return [("부품 가운데 위로", high, TRAVEL_MM_S), ("2 cm 위까지 내려가기", low, NEAR_MM_S), ("올라오기", high, NEAR_MM_S)]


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
    """파지 중심과 턱 위치를 그려 최신 결과와 번호를 붙인 사진을 저장한다."""
    out, z = color.copy(), eye.under(part["x"], part["y"]) + part["body"]

    def px(x, y):
        return eye.to_pixel(x, y, z)

    mask = np.zeros(color.shape[:2], dtype=np.uint8)
    mask[part["thing"]["at"]] = 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 140, 255), 2, cv2.LINE_AA)

    for k in range(3):
        a = math.radians(job["rz"][0] + JAW0_DEG + 120 * k)
        u, v, (gx, gy), r = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a)), job["grip"], job["radius"]
        box = [px(gx + (r + d) * u[0] + w * v[0], gy + (r + d) * u[1] + w * v[1]) for d, w in ((0, -7), (JAW_T, -7), (JAW_T, 7), (0, 7))]
        cv2.polylines(out, [np.array(box, np.int32)], True, (0, 215, 255), 4, cv2.LINE_AA)
    center = tuple(map(int, px(*job["grip"])))
    cv2.drawMarker(out, center, (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
    cv2.putText(out, f"Rz={job['rz'][0]:.1f} gap={job['gap']:.2f} torque proxy={job['torque_proxy']:.2f}",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv2.putText(out, f"1 object | X={part['x']:.1f} Y={part['y']:.1f} H={part['top']:.1f} mm",
                (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv2.putText(out, f"Body={part['body']:.1f} mm  Tip={job['tip_up']:.1f} mm  "
                f"Depth={part['top'] - job['tip_up']:.1f} mm",
                (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    ok, png = cv2.imencode(".png", out)
    if not ok:
        raise Stop("파지 계획 PNG를 인코딩하지 못했습니다.")
    data = png.tobytes()
    folder = PROJECT / "사진"
    latest = HERE / "captures" / "pick_align.png"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        latest.parent.mkdir(parents=True, exist_ok=True)
        number = max((int(match[1]) for path in folder.iterdir()
                      if (match := re.fullmatch(r"pick_align (\d+)\.png", path.name, re.I))),
                     default=0) + 1
        while True:
            photo = folder / f"pick_align {number}.png"
            try:
                stream = photo.open("xb")
            except FileExistsError:
                number += 1
                continue
            with stream:
                stream.write(data)
            break
        latest.write_bytes(data)
    except OSError as exc:
        raise Stop(f"파지 계획 사진을 저장할 수 없습니다. {exc}") from exc
    cv2.imshow("Grasp plan", out)
    cv2.waitKey(1)
    return photo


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
    eye = SimpleNamespace(find=lambda depth: [thing], table_z=lambda x, y: floor, under=lambda x, y: floor,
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
    if args == ["demo"]:
        demo_unknown()
        return
    if not args:
        args = ["real"]
    plan_only = args == ["plan"]
    if not plan_only and ("real" not in args or any(
            a not in ("real", "over") and not a.startswith("preset=") for a in args)):
        raise SystemExit("사용법: python pick_unknown.py demo | plan | real [preset=N] [over]")
    options = [a.split("=", 1)[1] for a in args if a.startswith("preset=")]
    if len(options) > 1:
        raise SystemExit("파지 번호는 하나만 지정하세요.")
    number = options[0] if options else "5"
    if not number.isdecimal() or int(number) not in gripper_io.GRIP_SIGNALS:
        raise SystemExit("유효한 파지 번호를 입력하세요.")
    print(f"보정 폴더 {CODE}" if plan_only else f"보정 폴더 {CODE} | 그리퍼 프리셋 {number}")
    if not plan_only and input("동작할까요? (y/n) > ").strip().lower() != "y":
        return
    real, name = not plan_only, "unknown"
    GRIP_PRESET[name] = int(number)
    limits = robot_io.load_limits(CODE / "D6" / "robot.json")
    if limits.home_pose is None:
        raise SystemExit("robot.json에 홈 포즈가 없습니다. code/D6에서 python 1_save_home.py real을 먼저 실행하세요.")
    shift = CODE / "D6" / "offset.json"
    shift = json.loads(shift.read_text(encoding="utf-8")) if shift.exists() else {}
    offset = float(shift.get("dx_mm", 0)), float(shift.get("dy_mm", 0))  # 사진 좌표 + offset = 로봇에 보낼 좌표
    fix = HERE / "grip_fix.json"  # 사진 좌표와 로봇 좌표의 어긋남. 실제로 집고 놓은 자리와 찍힌 자리로 구했다
    fix = json.loads(fix.read_text(encoding="utf-8")) if fix.exists() else None
    if fix:
        offset = 0.0, 0.0  # D6 보정값 대신 쓴다
        GRIP_SHIFT[:] = fix.get("shift", [0.0, 0.0])
        print(f"어긋남 보정을 씁니다: {fix['turn_deg']:+.1f}°, 그리퍼 치우침 {math.hypot(*GRIP_SHIFT):.1f} mm, 잰 날 {fix['date']}")
    eye = Eye(CODE, fix)
    gripper_io.GRIPPER_DOS = GRIPPER_DOS
    gripper_io.WAIT_PRESET, gripper_io.GRIP_PRESET_BY_CLASS = WAIT_PRESET, {name: GRIP_PRESET[name]}

    base = limits  # robot.json의 tool_offset_mm은 쓰지 않는다. 길이는 FINGER_MM
    camera = robot = gripper = world = None
    try:
        scene, camera = open_camera()
        if plan_only:
            shot = scene.capture(camera)
            if shot is None:
                raise Stop("사진을 찍지 못했습니다. 카메라 전원과 케이블을 보세요.")
            show_detection(shot[0], eye.find(shot[1]))
            part = look(eye, name, shot[1], offset)
            job = plan(eye, limits, part, offset)
            photo = save_photo(shot[0], eye, part, job)
            print(f"파지 계획 저장: {photo}")
            return
        robot = robot_io.connect(real, limits)
        gripper = gripper_io.connect_gripper(real, limits, robot, name)
        first, over = True, "over" in args
        while True:
            if not robot_io.at_home(robot, limits):
                raise Stop("로봇이 촬영 자세(홈)가 아닙니다. 9_app.py의 「촬영 대기 자세로 보내기」로 보낸 뒤 앱을 끄고 다시 하세요.")
            limits, tcp = match_tcp(robot, base, FINGER_MM)
            shot = scene.capture(camera)
            if shot is None:
                raise Stop("사진을 찍지 못했습니다. 카메라 전원과 케이블을 보세요.")
            try:
                things = eye.find(shot[1])
                show_detection(shot[0], things)

                part = look(eye, name, shot[1], offset)
                job = plan(eye, limits, part, offset)
                if over:
                    job["steps"] = plan_over(eye, part, job, offset)
                    job["steps"] = [(label, pose, min(speed, limits.speed_max_mm_s)) for label, pose, speed in job["steps"]]
                    for label, pose, speed in job["steps"]:
                        robot_io.check_pose(limits, pose, speed)
                photo = save_photo(shot[0], eye, part, job)
                print(f"파지 계획 저장: {photo}")
                print("[로봇 경로 검사]", flush=True)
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
            print(f"미등록 부품: 이송 중 회전 0°, 놓는 위치 {PLACE_XY}")
            print(f"  몸통 높이 {part['body']:.0f} mm, 턱이 닿는 지름 {job['radius'] * 2:.0f} mm, 닿는 거리 차이 {job['gap']:.1f} mm, 최소 접촉 폭 {job['width']:.1f} mm, 손끝 높이 {job['tip_up']:.0f} mm, 손목 {job['rz'][0]:.0f}° → {job['rz'][1]:.0f}°\n  사진: {photo}")

            def measured() -> bool:
                print(f"\n  멈췄습니다. 손가락 끝이 부품 맨 위에서 약 {job['above'] / 10:.0f} cm 위여야 하고, 턱 방향이 사진의 노란 네모와 같아야 합니다.")
                return input("  맞으면 손을 빼고 y, 아니면 Enter (홈으로 돌아갑니다) > ").strip().lower() == "y"

            print(f"  펜던트 TCP {tcp:.0f} mm, 코드가 더하는 길이 {limits.tool_offset_mm:.0f} mm")
            if real:
                if hasattr(os, "startfile"):
                    os.startfile(photo)
                if input("사진과 작업대, 비상정지를 확인했습니까? 파지를 시작할까요? (y/n) > ").strip().lower() != "y":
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
            asking = measured if real else None
            done = run(robot, limits, gripper, job["steps"], real, asking, world)
            robot_io.move_home(robot, limits)
            if not done:
                raise Stop("높이나 턱 방향이 달라 집지 않고 홈으로 돌아왔습니다. 잰 높이를 적어 두고 원인을 찾은 뒤 다시 하세요.")
            first = False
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
