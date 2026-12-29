"""시연 앱 — 집어서 놓기 엔진. gripper/1_pick_place.py의 main()을 계획(plan)과 동작(execute)으로 나눠 다시 쓴다.

  plan(real, cls_name)   경로를 만들고 검사한다. 로봇에 접속하지 않는다. 성공하면 일회용 확인 번호(token)를 돌려준다
  execute(token, real)   확인 번호가 마지막 plan의 것이고 아직 안 썼을 때만 로봇을 움직인다. 번호는 한 번 쓰면 버린다
  reset_slots()          물체를 놓은 자리 기록을 모두 지운다
  erase_object(...)      연습 장면에서 옮긴 물체를 바닥 depth와 바닥 색으로 지운다
- 경로·검사·이동은 motion/2_move_path.py, robot/robot_io.py, gripper/gripper_io.py를 파일 그대로 불러 쓴다(고치지 않는다)
- 놓을 곳: 클래스마다 motion/place.json의 자리 하나다. 물체를 놓은 자리는 captures/slots.json에 적고, 지우기 전에는 그 자리에 또 놓지 않는다
- pick_settings.json이 있으면 SAFE_Z_MM, DOWN_MM, JAW_OFFSET_FROM_TOOL_X_DEG, WRIST_RZ_RANGE_DEG를 move_path 모듈 값 대신 쓴다(plan 동안만)
  그리퍼를 달면 플랜지가 그리퍼 길이만큼 높아져 motion의 SAFE_Z_MM 200에 팔이 닿지 않을 수 있다. 그때 SAFE_Z_MM을 낮춘다
- 도달 검사: plan은 경유점마다 common/robot_view.py의 HCR-3A 모델 역기구학으로 플랜지 자세(손가락 끝 − tool_offset_mm)를 풀어 본다.
  하나라도 풀리지 않으면 경로를 만들지 않는다. 모델 기준이라 실물과 다를 수 있다
  실제 장비 plan은 6번 뒤 홈으로 가기 전에 곧게 올라가는 자리(6번 X, Y, 작업 범위 Z 위쪽 끝. robot_io.move_home)도 풀어 본다. 연습 robot.json은 위쪽 끝이 팔이 닿는 높이가 아니라 연습 plan은 건너뛴다
  jaw_symmetry_deg: 2지 그리퍼 180(motion 그대로), 3지 120. motion fold_jaw_turn은 180° 고정이라, plan 동안 모듈의 fold_jaw_turn을 같은 식에 N°를 넣은 함수로 바꿔 끼운다
  GRIP_DEPTH_MM: 있으면 2번(집는 높이)·5번(놓는 높이)을 윗면 + DOWN_MM 대신 윗면 − GRIP_DEPTH_MM(손가락 끝)으로 바꾼다. motion은 그리퍼가 없는 날이라 고치지 않는다
    깊이 검사(작업대, 턱 받침)와 내리는 식은 gripper/grasp_check.py의 checked_depth, lower_to_depth다. 실제 장비 plan은 gripper/gripper_io.py의 JAW_LENGTH_MM이 비어 있으면 멈춘다
- 집기 전 검사: 실제 장비 plan은 gripper/grasp_check.py로 세 턱이 내려갈 자리가 비었는지 vision 장면 depth에서 본다. 걸리면 경로를 만들지 않는다. 연습 plan은 건너뛴다
실행: 앱(rotation_check_app.py)이 부른다. 단독 실행 없음
읽는 파일: ../robot/base_target.json, ../robot/robot.json, ../robot/offset.json(없으면 보정 없이 간다), ../motion/place.json, ../motion/2_move_path.py, ../gripper/gripper_io.py, ../common/robot_view.py, ../common/robot_model/hcr3a.npz, pick_settings.json, captures/slots.json
          실제 장비 plan은 ../gripper/grasp_check.py와 그 파일이 읽는 ../vision/target.json(장면 depth·마스크), ../robot/intrinsics.json, ../robot/T_base_cam.json도 읽는다
쓰는 파일: captures/slots.json, app_log.csv
"""

import contextlib
import csv
import dataclasses
import importlib
import importlib.util
import json
import math
import secrets
import sys
import time
from datetime import datetime
from pathlib import Path
from types import ModuleType

import numpy as np

import angle_check

ROOT = Path(__file__).resolve().parent.parent  # rotation_check 폴더. robot, motion, gripper, main이 이 아래에 있다. 시험에서는 root 인자로 바꾼다
GRIP_AT = 2  # 이 경유점에 도착하면 그리퍼를 닫는다 (집는 높이). gripper/1_pick_place.py와 같다
RELEASE_AT = 5  # 이 경유점에 도착하면 그리퍼를 연다 (놓는 높이)
GRIPPER_TEXT = {GRIP_AT: "닫기(집기)", RELEASE_AT: "열기(놓기)"}
PLACE_FIX_DEG = 0.0  # 각도 확인: 놓을 때 손목을 더 돌리는 각도. 정중앙을 집던 12/28에는 10회 평균 −15.4° 틀어졌다. 집는 중심을 옮긴 뒤(GRIP_SHIFT_BY_CLASS) 다시 재서 남은 만큼만 넣는다
GRIP_SHIFT_BY_CLASS = {"eraser": 11.0}  # 집는 중심을 물체 가운데에서 두 턱 쪽으로 옮기는 거리(mm). 긴 옆면에 세 턱이 거의 동시에 닿게 한다. 지우개 66 × 41 mm와 턱 폭 14 mm로 계산한 값이고 실측 전이다. 여기 없는 물체는 0
POSE_SETTLE_S = 2.0  # 도착 신호 뒤 로봇이 보고하는 자세가 따라올 때까지 기다리는 한도(s)
POSE_TOL_MM = 2.0
LOG_HEADER = [
    "time", "mode", "class", "slot", "object_x_mm", "object_y_mm", "raw_x_mm", "raw_y_mm", "offset_dx_mm", "offset_dy_mm",
    "grip_z_mm", "place_x_mm", "place_y_mm", "expected_total_s", "actual_total_s", "do_on_waypoint", "do_off_waypoint",
    "completed", "result", "wait_ok", "overrides",
]
SETTING_KEYS = ("SAFE_Z_MM", "DOWN_MM", "JAW_OFFSET_FROM_TOOL_X_DEG", "WRIST_RZ_RANGE_DEG")
JAW_DRAW_LENGTH_MM = 28.0  # gripper/gripper_io.py의 JAW_LENGTH_MM이 비어 있을 때 디지털 트윈이 그리는 턱 길이(도면의 턱 막대 길이. motion/path_sim.py와 같은 값)
MISMATCH = "확인 번호가 맞지 않습니다. 경로를 다시 만든 뒤 새 확인 번호로 동작하세요. 로봇은 움직이지 않았습니다."
TURN_LIFT_MM = 60.0  # 제자리 돌리기: 옮길 때 높이까지 남은 이 구간을 올라가며 돈다. 제자리에서 회전만 하는 직선 이동은 속도(mm/s)가 회전에 어떻게 걸리는지 확인하지 못해 쓰지 않는다
TURN_DEG_S = 20.0  # 제자리 돌리기의 회전 속도 상한(°/s). 놓을 곳으로 옮기며 도는 속도(60°를 약 2.7 s)와 비슷하다
STALE = "경로를 만든 뒤 ../robot/base_target.json이나 ../robot/offset.json이 바뀌었습니다. 경로를 다시 만드세요."

_modules: dict[Path, ModuleType] = {}  # shortcut: 한 번 불러온 robot·motion·gripper 모듈은 앱을 다시 켜기 전까지 다시 읽지 않는다
_latest: dict = {}  # 마지막 plan 결과. 한 번에 한 실행만 돈다(스펙 5절)


def _dirs(root: Path | None) -> tuple[Path, Path, Path, Path, Path]:
    base = ROOT if root is None else root
    return base, base / "robot", base / "motion", base / "gripper", base / "main"


def _load_file(name: str, path: Path, cwd: Path) -> ModuleType:
    """숫자로 시작하는 파일 이름도 불러온다. motion 파일이 ../robot을 cwd 기준으로 찾으므로 cwd를 main으로 옮겨 불러온다."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with contextlib.chdir(cwd):
        spec.loader.exec_module(module)
    return module


def _load_move_path(root: Path | None) -> ModuleType:
    base, robot_dir, motion_dir, _, main_dir = _dirs(root)
    key = (base / "motion").resolve()
    if key in _modules:
        return _modules[key]
    path = motion_dir / "2_move_path.py"
    if not path.exists():
        raise SystemExit("motion/2_move_path.py가 없습니다. motion 폴더를 main 옆에 두세요.")
    if any("_" * 4 in line.split("#")[0] for line in path.read_text(encoding="utf-8").splitlines()):
        raise SystemExit("motion/2_move_path.py에 빈칸(밑줄 4개)이 남아 있습니다. motion 빈칸을 먼저 채우세요.")
    if not (robot_dir / "robot_io.py").exists():
        raise SystemExit("robot/robot_io.py가 없습니다. robot 폴더를 main 옆에 두세요.")
    sys.path.insert(0, str(robot_dir.resolve()))  # motion 파일이 import하는 robot_io를 찾게 한다
    _modules[key] = _load_file(f"_main_move_path_{len(_modules)}", path, main_dir)
    return _modules[key]


def _load_gripper_io(root: Path | None) -> ModuleType:
    base, _, _, gripper_dir, main_dir = _dirs(root)
    key = (base / "gripper").resolve()
    if key not in _modules:
        if not (gripper_dir / "gripper_io.py").exists():
            raise SystemExit("gripper/gripper_io.py가 없습니다. gripper 폴더를 main 옆에 두세요.")
        _modules[key] = _load_file(f"_main_gripper_io_{len(_modules)}", gripper_dir / "gripper_io.py", main_dir)
    return _modules[key]


def _load_robot_view(root: Path | None) -> ModuleType | None:
    """common/robot_view.py(HCR-3A 모델·역기구학). robot_view.py나 robot_model/hcr3a.npz가 없으면 None."""
    common_dir = _dirs(root)[0] / "common"
    if not ((common_dir / "robot_view.py").exists() and (common_dir / "robot_model" / "hcr3a.npz").exists()):
        return None
    key = common_dir.resolve()
    if key not in _modules:
        _modules[key] = _load_file(f"_main_robot_view_{len(_modules)}", common_dir / "robot_view.py", common_dir)
    return _modules[key]


def _flange_from_tip(view: ModuleType, dh, real: bool, limits) -> tuple[np.ndarray, np.ndarray | None]:
    """(손가락 끝 자세 → HCR-3A 모델 플랜지 4×4, 촬영 대기 관절값 또는 None).

    플랜지 = 손가락 끝에서 tool_offset_mm만큼 도구 Z축으로 뺀 자리. 실제 장비는 저장한 촬영 대기 관절값·플랜지 자세 한 쌍으로
    로봇이 보고한 플랜지 좌표계와 모델 플랜지 좌표계의 차이를 맞춘다. 연습 로봇은 관절값이 없어 촬영 대기 자세 자리에서 구한다."""
    to_flange = np.eye(4)
    to_flange[2, 3] = -limits.tool_offset_mm
    if real and limits.home_joints_deg is not None:
        home = np.array(limits.home_joints_deg, dtype=float)
        if limits.home_pose is not None:
            to_flange = to_flange @ np.linalg.inv(view.pose_matrix(view.pose6(limits.home_pose))) @ view.link_frames(dh, home)[6]
        return to_flange, home
    return to_flange, None if limits.home_pose is None else view.practice_joints(dh, limits.home_pose)


def gripper_shape(root: Path | None, real: bool, limits) -> tuple[dict | None, str]:
    """디지털 트윈이 그릴 그리퍼와 못 그리는 이유 한 줄. 그리퍼가 6번 축 플랜지에 달린 모양은 값 둘로 정한다:
    길이(robot.json의 tool_offset_mm)와 첫 턱이 도구 X축에서 돌아간 각도(JAW_OFFSET_FROM_TOOL_X_DEG, pick_settings.json이 있으면 그 값).

    tip은 모델 플랜지에서 본 손가락 끝 좌표계(4×4)다. 턱 치수는 gripper/gripper_io.py에서 읽는다."""
    view = _load_robot_view(root)
    if view is None:
        return None, ""  # 로봇을 못 그리는 이유는 reach가 알린다
    if limits.tool_offset_mm <= 0:
        return None, "robot/robot.json의 tool_offset_mm(그리퍼 길이)이 0이라 그리퍼를 그리지 않았습니다. 연습 파일은 0입니다."
    jaw = _load_gripper_io(root)
    sizes = (jaw.JAW_OPEN_DIAMETER_MM, jaw.JAW_CLOSED_DIAMETER_MM, jaw.JAW_THICK_MM, jaw.JAW_WIDTH_MM)
    if any(size is None for size in sizes):
        return None, "gripper/gripper_io.py의 턱 치수(JAW_…)가 비어 있어 그리퍼를 그리지 않았습니다."
    offset = read_settings(root).get("JAW_OFFSET_FROM_TOOL_X_DEG")
    if offset is None:
        offset = _load_move_path(root).JAW_OFFSET_FROM_TOOL_X_DEG
    to_flange, _ = _flange_from_tip(view, view.load_dh(), real, limits)
    return {
        "tip": np.linalg.inv(to_flange).round(3).tolist(), "length_mm": limits.tool_offset_mm, "jaw_offset_deg": float(offset),
        "open_mm": sizes[0], "closed_mm": sizes[1], "thick_mm": sizes[2], "width_mm": sizes[3],
        "jaw_length_mm": min(jaw.JAW_LENGTH_MM or JAW_DRAW_LENGTH_MM, limits.tool_offset_mm),
    }, ""


def reach(root: Path | None, real: bool, limits, poses: list) -> tuple[list | None, list, str]:
    """common HCR-3A 모델 관절값: (촬영 대기 자세, 경유점마다, 못 푼 이유 한 줄). poses는 손가락 끝 자세.

    손가락 끝 자세를 플랜지로 바꾸는 식은 _flange_from_tip이다.
    촬영 대기 자세를 풀지 못해도 경유점은 시작 자세 여러 개로 풀어 본다. 경유점 n을 못 풀면 그 앞까지만 돌려준다."""
    view = _load_robot_view(root)
    if view is None:
        return None, [], "common/robot_view.py·robot_model/hcr3a.npz가 없어 HCR-3A 모델로 팔이 닿는지 보지 못합니다. common 폴더를 main 옆에 두세요."
    dh = view.load_dh()
    to_flange, home = _flange_from_tip(view, dh, real, limits)
    joints, near = [], home
    for n, pose in enumerate(poses, 1):
        flange = view.pose_matrix(view.pose6(pose)) @ to_flange
        seeds = view.PRACTICE_SEEDS if near is None else [near, *view.PRACTICE_SEEDS]
        near = next((j for s in seeds if (j := view.solve(dh, s, flange)) is not None), None)
        if near is None:
            return (None if home is None else home.round(2).tolist()), joints, f"경유점 {n}(손가락 끝 Z {pose.z_mm:.1f} mm)에 HCR-3A 모델 팔이 닿지 않습니다"
        joints.append(near.round(2).tolist())
    return (None if home is None else home.round(2).tolist()), joints, ""


def load_robot_io(root: Path | None = None) -> ModuleType:
    """motion/2_move_path.py가 쓰는 robot/robot_io 모듈. 앱의 촬영 대기 자세 확인·장비 테스트가 같은 모듈을 쓴다."""
    return _load_move_path(root).robot_io


def connect_gripper(real: bool, limits, robot, root: Path | None = None, name: str | None = None):
    """그리퍼에 접속하는 단 하나의 자리. 지금은 gripper/gripper_io. 전동 그리퍼(JEGK) 어댑터는 여기만 바꾼다. name은 집을 물체 이름이다(파지 위치 번호를 고른다)."""
    return _load_gripper_io(root).connect_gripper(real, limits, robot, name)


def gripper_wait_s(root: Path | None = None) -> float:
    """그리퍼에 여닫기 명령을 준 뒤 반대 명령을 주기까지 기다릴 시간(s). gripper/gripper_io.py의 GRIP_WAIT_S와 JEGK_MOVE_S 가운데 긴 쪽이다."""
    gripper_io = _load_gripper_io(root)
    return max(gripper_io.GRIP_WAIT_S, gripper_io.JEGK_MOVE_S)


def discard() -> None:
    """마지막 plan의 경로와 확인 번호를 버린다. 다시 plan하기 전에는 execute가 로봇을 움직이지 않고, 디지털 트윈도 경로를 그리지 않는다."""
    _latest.clear()


def read_settings(root: Path | None = None) -> dict:
    """pick_settings.json. 없으면 빈 dict(move_path 모듈 값 그대로)."""
    path = _dirs(root)[4] / "pick_settings.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise SystemExit("main/pick_settings.json이 깨져 있습니다. 앱의 설정 화면에서 다시 저장하거나 파일을 지우세요.") from None


def _fold(period_deg: float):
    """motion fold_jaw_turn과 같은 식. 180이면 [−90, 90), 120이면 [−60, 60)."""
    half = period_deg / 2.0
    return lambda deg: (deg + half) % period_deg - half


@contextlib.contextmanager
def overrides(move_path: ModuleType, settings: dict):
    """settings 값을 move_path 모듈에 덮어쓰고, 끝나면 되돌린다. 모듈 값과 다르게 쓴 항목을 {이름: 값}으로 내준다."""
    new = {k: settings[k] for k in SETTING_KEYS if settings.get(k) is not None}
    if "WRIST_RZ_RANGE_DEG" in new:
        new["WRIST_RZ_RANGE_DEG"] = tuple(float(a) for a in new["WRIST_RZ_RANGE_DEG"])
    symmetry = settings.get("jaw_symmetry_deg")
    if symmetry is not None:
        if symmetry <= 0:
            raise SystemExit("main/pick_settings.json의 jaw_symmetry_deg는 0보다 커야 합니다(2지 180, 3지 120).")
        new["fold_jaw_turn"] = _fold(float(symmetry))
    old = {k: getattr(move_path, k) for k in new}
    used = {k: v for k, v in new.items() if k != "fold_jaw_turn" and v != old[k]}
    if symmetry is not None and float(symmetry) != 180.0:
        used["jaw_symmetry_deg"] = symmetry
    for k, v in new.items():
        setattr(move_path, k, v)
    try:
        yield used
    finally:
        for k, v in old.items():
            setattr(move_path, k, v)


def _slots_path(root: Path | None) -> Path:
    return _dirs(root)[4] / "captures" / "slots.json"


def read_used(root: Path | None) -> list[str]:
    """물체를 놓은 자리의 클래스 이름들. captures/slots.json이 없으면 빈 목록."""
    path = _slots_path(root)
    if not path.exists():
        return []
    return [key for key, used in json.loads(path.read_text(encoding="utf-8")).get("used", {}).items() if used]


def reset_slots(root: Path | None = None) -> None:
    """물체를 놓은 자리 기록을 모두 지운다(앱의 「놓을 곳 비우기」)."""
    _write_used(root, [])


def _write_used(root: Path | None, keys: list[str]) -> None:
    path = _slots_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"used": dict.fromkeys(keys, True)}, ensure_ascii=False, indent=2), encoding="utf-8")


def place_name(key: str) -> str:
    """화면에 쓸 놓을 곳 이름. 클래스별 자리가 없는 물체는 모두 공통 자리로 간다."""
    return "공통" if key == "default" else key


def free_place(root: Path | None, key: str, point: dict) -> dict:
    """클래스 key의 놓을 곳 {key, name, x_mm, y_mm, z_mm}. point는 place.json의 자리다. 이미 물체를 놓았으면 SystemExit."""
    if key in read_used(root):
        where = "공통 놓을 곳" if key == "default" else f"「{key}」의 놓을 곳"
        own = " 클래스마다 따로 놓으려면 motion에서 python 1_save_place.py class로 자리를 저장하세요." if key == "default" else ""
        raise SystemExit(
            f"{where}(X {point['x_mm']:.0f}, Y {point['y_mm']:.0f})에 이미 물체를 놓았습니다. 카메라로 본 것이 아니라 앞서 옮길 때 앱에 남은 기록입니다. "
            f"그 자리를 비우고 「놓을 곳 비우기」를 누른 뒤 다시 촬영하세요. 다른 물체를 옮기려던 것이면 vision/2_pick_target.py의 TARGET을 그 물체의 번호로 바꾸세요.{own}"
        )
    return {"key": key, "name": place_name(key), **{k: point[k] for k in ("x_mm", "y_mm", "z_mm")}}


def _read_offset(move_path: ModuleType, robot_dir: Path, real: bool) -> dict | None:
    path = robot_dir / "offset.json"
    if not path.exists():  # gripper/1_pick_place.py와 같다. 보정 없이(dx 0, dy 0) 간다. 준비 점검 M7이 경고로 알린다
        return None
    offset = move_path.read_json(path, "robot에서 오프셋을 다시 만드세요.")
    if real and offset.get("practice") is not False:
        raise SystemExit("../robot/offset.json이 연습 값입니다. 실제 로봇으로 robot에서 잰 offset.json으로 바꾸세요.")
    move_path.check_offset(offset)
    return offset


def _check_spots(move_path: ModuleType, target: dict, place: dict, inplace: bool = False) -> None:
    """gripper/1_pick_place.py와 같은 검사: 같은 자리(제자리 돌리기면 건너뛴다), SAFE_Z."""
    if not inplace and math.dist((target["x_mm"], target["y_mm"]), (place["x_mm"], place["y_mm"])) < move_path.SAME_SPOT_MM:
        raise SystemExit("물체와 놓을 곳이 같은 자리입니다. 물체를 집을 자리에 두고 다시 실행하세요. 연습 장면에서 멈췄으면 다른 장면 번호로 실행합니다(예: python 2_run_all.py 1).")
    for label, spot in (("물체 가장 높은 곳", target), ("놓을 곳 윗면", place)):
        if spot["z_mm"] + move_path.DOWN_MM >= move_path.SAFE_Z_MM:
            raise SystemExit(f"{label} Z {spot['z_mm']:.1f} mm + DOWN_MM이 SAFE_Z_MM {move_path.SAFE_Z_MM:.0f} mm 이상입니다.")


def _load_grasp_check(root: Path | None) -> ModuleType:
    _, _, _, gripper_dir, main_dir = _dirs(root)
    key = (gripper_dir / "grasp_check.py").resolve()
    if key not in _modules:
        if not key.exists():
            raise SystemExit("gripper/grasp_check.py가 없습니다. gripper 폴더를 main 옆에 두세요.")
        _modules[key] = _load_file(f"_main_grasp_check_{len(_modules)}", key, main_dir)
    return _modules[key]


def _lower_for_grip(root: Path | None, real: bool, settings: dict, name: str, target: dict, spot: dict, path: list[tuple]) -> tuple[list[tuple], float | None]:
    """pick_settings.json에 GRIP_DEPTH_MM이 있으면 gripper/grasp_check.py로 깊이를 검사하고 2번·5번을 윗면 − 깊이로 내린다. (경로, 쓴 깊이 또는 None).

    gripper/gripper_io.py의 GRIP_DEPTH_BY_CLASS에 물체 이름이 있으면 그 깊이가 앞선다.
    놓을 때도 같은 깊이로 내려야 물체 바닥이 작업대에 닿는다. 놓을 곳 높이는 release_top이 정한다."""
    if settings.get("GRIP_DEPTH_MM") is None:
        return path, None
    checks, gripper_io = _load_grasp_check(root), _load_gripper_io(root)
    depth = checks.checked_depth(gripper_io.grip_depth(name, settings["GRIP_DEPTH_MM"]), target.get("height_mm"), gripper_io.JAW_LENGTH_MM, real)
    return checks.lower_to_depth(path, {GRIP_AT: target["z_mm"], RELEASE_AT: checks.release_top(target["z_mm"], spot["z_mm"])}, depth), depth


def _grasp_check(root: Path | None, move_path: ModuleType, raw: dict, target: dict, path: list[tuple]) -> None:
    """gripper/grasp_check.py로 세 턱이 내려갈 자리를 vision 장면 depth에서 본다. 걸리면 SystemExit. 턱 자리는 보정 전 물체 자리(raw)에서 집는 중심을 옮긴 만큼(경로 − target) 떨어진 곳을 본다."""
    jaw = _load_gripper_io(root)
    grip = path[GRIP_AT - 1][1]
    jaw0_deg = grip.rotation_deg[2] + move_path.JAW_OFFSET_FROM_TOOL_X_DEG
    _load_grasp_check(root).check(_dirs(root)[0], raw["x_mm"] + grip.x_mm - target["x_mm"], raw["y_mm"] + grip.y_mm - target["y_mm"], grip.z_mm, jaw0_deg, jaw.JAW_OPEN_DIAMETER_MM, jaw.JAW_THICK_MM, jaw.JAW_WIDTH_MM, jaw.JAW_CLOSED_DIAMETER_MM, raw["name"] in jaw.SOFT_CLASSES)


def _turn_in_place(move_path: ModuleType, path: list[tuple]) -> list[tuple]:
    """grip_path의 3번을 TURN_LIFT_MM만큼 낮추고, 4번으로 올라가는 동안 TURN_DEG_S 이하로 돌게 속도를 정한다."""
    out = list(path)
    (_, low, near), (_, high, _) = path[2], path[3]
    turn = abs(high.rotation_deg[2] - low.rotation_deg[2])
    out[2] = ("들어올리기", dataclasses.replace(low, z_mm=low.z_mm - TURN_LIFT_MM), near)
    out[3] = ("올리며 돌리기", high, min(near, TURN_LIFT_MM * TURN_DEG_S / max(turn, 1e-6)))
    if out[2][1].z_mm <= path[GRIP_AT - 1][1].z_mm:
        raise SystemExit("제자리에서 돌릴 높이가 모자랍니다. SAFE_Z_MM이 집는 높이보다 충분히 높은지 보세요.")
    return out


def _turn_speed(speed: float, before, after) -> float:
    """before에서 after로 가는 동안 손목이 TURN_DEG_S보다 빨리 돌지 않게 낮춘 속도(mm/s)."""
    turn = abs(after.rotation_deg[2] - before.rotation_deg[2])
    far = math.dist((before.x_mm, before.y_mm, before.z_mm), (after.x_mm, after.y_mm, after.z_mm))
    return min(speed, far * TURN_DEG_S / max(turn, 1e-6))


def _shift_grip(root: Path | None, move_path: ModuleType, name: str, target: dict, path: list[tuple]) -> list[tuple]:
    """집는 중심(1~3번)을 혼자 있는 턱의 반대쪽, 곧 두 턱 쪽으로 옮긴다. 놓을 때(4~6번)는 손목이 돈 만큼 돌린 방향으로 옮겨 물체 가운데가 놓을 곳에 온다."""
    shift, yaw = GRIP_SHIFT_BY_CLASS.get(name, 0.0), target.get("yaw_base_deg")
    if not shift or yaw is None:
        return path
    grip_rz = path[GRIP_AT - 1][1].rotation_deg[2]
    jaws = _load_grasp_check(root).jaw_directions(grip_rz + move_path.JAW_OFFSET_FROM_TOOL_X_DEG)
    single = min(jaws, key=lambda deg: abs(angle_check.half_turn(deg - yaw - 90.0)))  # 긴 옆면을 똑바로 누르는 턱
    out = []
    for way, pose, speed in path:
        a = math.radians(single + pose.rotation_deg[2] - grip_rz)
        out.append((way, dataclasses.replace(pose, x_mm=pose.x_mm - shift * math.cos(a), y_mm=pose.y_mm - shift * math.sin(a)), speed))
    return out


def _to_angle(root: Path | None, move_path: ModuleType, limits, target: dict, spot: dict, path: list[tuple], want_deg: float) -> list[tuple]:
    """놓는 자세(4~6번)를 물체의 긴 변이 want_deg(베이스 X축 기준)가 되는 손목 각도로 바꾸고, 7번으로 카메라를 놓은 자리 바로 위에 세운다.

    7번에서는 손목을 원래 각도로 되돌린다. 그래야 카메라 보정 범위 안이고 사진 속 그리퍼 자리가 늘 같다."""
    robot_io, home_rz = move_path.robot_io, limits.tool_rotation_deg[2]
    low, high = move_path.WRIST_RZ_RANGE_DEG
    first = path[GRIP_AT - 1][1].rotation_deg[2] + want_deg - target["yaw_base_deg"] + PLACE_FIX_DEG
    turns = [rz for n in range(-3, 4) if low <= (rz := first + 180.0 * n) <= high]
    if not turns:
        raise SystemExit(f"원하는 각도 {want_deg:.0f}°로 놓을 손목 각도가 손목 범위 {low:.0f}~{high:.0f}° 안에 없습니다. 지우개를 조금 돌려 놓고 다시 하세요.")
    rz = min(turns, key=lambda a: abs(a - home_rz))
    out = [*path[:3], *((name, dataclasses.replace(pose, rotation_deg=(*pose.rotation_deg[:2], rz)), speed) for name, pose, speed in path[3:])]
    out = _shift_grip(root, move_path, target["name"], target, out)
    out[3] = (out[3][0], out[3][1], _turn_speed(out[3][2], out[2][1], out[3][1]))
    robot_dir = _dirs(root)[1]
    save_home, k = angle_check.load_save_home(robot_dir), json.loads((robot_dir / "intrinsics.json").read_text(encoding="utf-8"))

    def tip(x: float, y: float):
        return robot_io.Pose(x, y, move_path.SAFE_Z_MM, limits.tool_rotation_deg)

    def camera_at(x: float, y: float) -> np.ndarray:
        _, joints, why = reach(root, True, limits, [tip(x, y)])
        if why:
            raise SystemExit(f"카메라를 놓은 자리 바로 위에 세울 수 없습니다: {why}. 로봇은 움직이지 않았습니다.")
        return angle_check.camera_pose(save_home, robot_io.to_flange(limits, tip(x, y)), joints[0])

    look = tip(*angle_check.look_xy(camera_at, k, (spot["x_mm"], spot["y_mm"]), target["z_mm"]))
    return [*out, ("카메라를 바로 위로", look, _turn_speed(move_path.TRAVEL_MM_S, out[-1][1], look))]


def _check_turned_jaws(root: Path | None, move_path: ModuleType, raw: dict, target: dict, path: list[tuple]) -> None:
    """제자리에 돌려 놓고 벌린 세 턱 자리에 다른 물체가 없는지 본다. 사진 속 목표 물체 자신은 들려 나가므로 뺀다."""
    jaw, checks = _load_gripper_io(root), _load_grasp_check(root)
    pose = path[RELEASE_AT - 1][1]
    points, in_target = checks.scene_points(_dirs(root)[0])
    found = checks.blocked_jaws(points, in_target, raw["x_mm"] + pose.x_mm - target["x_mm"], raw["y_mm"] + pose.y_mm - target["y_mm"], pose.z_mm, pose.rotation_deg[2] + move_path.JAW_OFFSET_FROM_TOOL_X_DEG, jaw.JAW_OPEN_DIAMETER_MM, jaw.JAW_THICK_MM, jaw.JAW_WIDTH_MM, True)
    if found:
        raise SystemExit(f"돌려 놓을 자리 검사: {' / '.join(found)}. 지우개를 넓은 곳으로 옮기고 다시 찍으세요. 로봇은 움직이지 않았습니다.")


def _rows(move_path: ModuleType, path: list[tuple]) -> list[dict]:
    seconds = move_path.segment_seconds(path)
    return [
        {
            "n": n, "name": name, "x_mm": pose.x_mm, "y_mm": pose.y_mm, "z_mm": pose.z_mm, "speed_mm_s": speed,
            "expected_s": None if seconds[n - 1] is None else round(seconds[n - 1], 1), "gripper": GRIPPER_TEXT.get(n, ""),
        }
        for n, (name, pose, speed) in enumerate(path, 1)
    ]


def _check_reach(root: Path | None, real: bool, move_path: ModuleType, limits, path: list[tuple]) -> None:
    """경유점마다, 실제 장비면 홈으로 가기 전에 올라가는 자리까지 모델 팔이 닿는지 본다. 닿지 않으면 SystemExit."""
    poses = [pose for _, pose, _ in path]
    last, z_top = poses[-1], limits.workspace_mm[2][1]
    if real and last.z_mm < z_top:  # move_home이 6번 자리에서 이 높이까지 곧게 올린다
        poses.append(move_path.robot_io.Pose(last.x_mm, last.y_mm, z_top, last.rotation_deg))
    _, joints, why = reach(root, real, limits, poses)
    if not why:
        return
    if len(joints) == len(path):  # 경유점은 모두 닿고 올라가는 자리만 닿지 않는다
        raise SystemExit(
            f"도달 검사: 물체를 놓은 뒤 홈으로 가기 전에 놓을 곳 위(X {last.x_mm:.0f}, Y {last.y_mm:.0f})에서 손가락 끝 Z {z_top:.1f} mm까지 곧게 올라가는데, "
            f"HCR-3A 모델 팔이 그 높이에 닿지 않습니다. 놓을 곳을 로봇 가까이 옮깁니다. SAFE_Z_MM을 낮춰도 이 높이는 바뀌지 않고, robot.json의 작업 범위 Z는 낮추지 않습니다. "
            "아무 경유점으로도 움직이지 않았습니다."
        )
    raise SystemExit(
        f"도달 검사: {why}. 그리퍼 길이 {limits.tool_offset_mm:g} mm. pick_settings.json의 SAFE_Z_MM(지금 {move_path.SAFE_Z_MM:g} mm)을 낮추거나 "
        "놓을 곳·물체를 로봇 가까이 둡니다. 아무 경유점으로도 움직이지 않았습니다."
    )


def _plan_inner(real: bool, cls_name: str | None, root: Path | None, nooffset: bool, inplace: bool, want_deg: float | None, look) -> dict:
    move_path = _load_move_path(root)
    robot_io = move_path.robot_io
    _, robot_dir, motion_dir, _, _ = _dirs(root)
    settings = read_settings(root)
    target_path, place_path, robot_path = robot_dir / "base_target.json", motion_dir / "place.json", robot_dir / "robot.json"
    target = move_path.read_json(target_path, "robot/2_to_base.py를 먼저 실행하세요.")
    place = move_path.read_json(place_path, "motion 폴더에서 0_make_sample.py(연습)나 1_save_place.py(실제 장비)를 먼저 실행하세요.")
    if not robot_path.exists():
        raise SystemExit("../robot/robot.json이 없습니다. robot 폴더에서 0_make_sample.py를 실행하거나 강사의 파일을 받으세요.")
    limits = robot_io.load_limits(robot_path)
    if real:
        for path, data in ((target_path, target), (place_path, place)):
            if data.get("practice") is not False:
                raise SystemExit(f"{path.as_posix()}이 연습 파일입니다. 실제 장비로 다시 만드세요.")
    raw = target
    offset = None if nooffset else _read_offset(move_path, robot_dir, real)
    with overrides(move_path, settings) as used:
        target = move_path.apply_offset(raw, offset)
        name = cls_name or target["name"]
        by_class = place.get("by_class") or {}
        key = name if name in by_class else "default"  # 클래스별 놓을 곳이 없으면 앱 놓을 곳 화면·M11과 같은 이름
        if inplace:
            slot = {"key": None, "name": "제자리", **{k: target[k] for k in ("x_mm", "y_mm", "z_mm")}}
        else:
            slot = free_place(root, key, move_path.choose_place(place, name))
        spot = {**place, **{k: slot[k] for k in ("x_mm", "y_mm", "z_mm")}}
        _check_spots(move_path, target, spot, inplace)
        path = move_path.grip_path(target, spot, limits)  # gripper와 같은 손목 자세. 덮어쓴 JAW·손목 범위·턱 대칭이 여기 반영된다
        path, depth = _lower_for_grip(root, real, settings, name, target, spot, path)
        if inplace:
            path = _turn_in_place(move_path, path)
        if want_deg is not None:
            path = _to_angle(root, move_path, limits, target, spot, path, want_deg)
        else:
            path = _shift_grip(root, move_path, name, target, path)
        if depth is not None:
            used["GRIP_DEPTH_MM"] = depth
        try:
            move_path.check_path(path, limits)
        except robot_io.SafetyError as e:
            raise SystemExit(f"안전 검사: {e} 아무 경유점으로도 움직이지 않았습니다.") from None
        _check_reach(root, real, move_path, limits, path)
        if real:
            _grasp_check(root, move_path, raw, target, path)
            if inplace:
                _check_turned_jaws(root, move_path, raw, target, path)
        rows = _rows(move_path, path)
        grip = {"grip_rz_deg": round(path[0][1].rotation_deg[2], 1)}
    token = secrets.token_hex(4)
    _latest.clear()
    _latest.update(
        look=look, token=token, used=False, real=real, root=root, path=path, limits=limits, target=target, raw=raw, offset=offset, nooffset=nooffset, slot=slot, spot=spot,
        cls=name, overrides=used, expected_s=round(sum(r["expected_s"] or 0.0 for r in rows), 1),
    )
    return {"token": token, "path": rows, "slot": slot, "overrides_used": used, "ok": True, "reason": "", **grip}


def plan(real: bool, cls_name: str | None = None, root: Path | None = None, nooffset: bool = False, inplace: bool = False, want_deg: float | None = None, look=None) -> dict:
    """경로를 만들고 검사한다. 로봇에 접속하지 않는다. 실패는 raise하지 않고 ok False와 이유로 돌려준다.

    cls_name이 None이면 base_target.json의 name으로 놓을 곳을 고른다. 다시 부르면 이전 확인 번호는 무효다.
    nooffset이면 robot/offset.json을 읽지 않고 보정 없이 간다(motion/2_move_path.py nooffset과 같다).
    inplace면 놓을 곳 대신 집은 자리에 놓는다. 놓는 각도는 놓을 곳에 놓을 때와 같다(시간 측정의 알고리즘 2).
    want_deg가 있으면 물체의 긴 변이 그 각도가 되게 놓고 카메라를 바로 위에 세운 뒤(7번) look(플랜지 자세, 관절값, 홈에서 보고한 플랜지 자세)를 부른다. 돌려준 값은 execute의 look이다.
    """
    _latest.clear()
    try:
        return _plan_inner(real, cls_name, root, nooffset, inplace, want_deg, look)
    except SystemExit as e:
        return {"token": None, "path": [], "slot": None, "overrides_used": {}, "ok": False, "reason": str(e)}


class _Run:
    """execute 한 번의 진행 상태. 로그와 멈춤 문구가 읽는다."""

    def __init__(self) -> None:
        self.started = False  # 첫 이동을 시작했는가
        self.where = "로봇 연결"
        self.do_on = False
        self.on_n = self.off_n = 0
        self.wait_ok = True
        self.done = False
        self.legs: list[float] = []
        self.error: str | None = None
        self.look = None  # 카메라를 바로 위에 세우고 부른 look의 결과
        self.laps: list[float] = []  # 접속부터 홈 복귀까지 빈틈없이 나눈 시간(s). 순서는 rotation_check_app.py의 BENCH_MOVES
        self._clock = time.monotonic()

    def lap(self) -> None:
        now = time.monotonic()
        self.laps.append(now - self._clock)
        self._clock = now


def _settled_pose(robot, goal):
    """로봇이 보고하는 플랜지 자세. 완료 신호보다 늦게 갱신될 수 있어 goal 가까이 올 때까지 기다린다. 끝내 다르면 None."""
    deadline = time.monotonic() + POSE_SETTLE_S
    while time.monotonic() < deadline:
        time.sleep(0.3)  # 멈춘 뒤 흔들림도 가라앉힌다
        now = robot.tool_pose()
        if math.dist((now.x_mm, now.y_mm, now.z_mm), (goal.x_mm, goal.y_mm, goal.z_mm)) <= POSE_TOL_MM:
            return now
    return None


def _drive(mods: tuple[ModuleType, ModuleType], p: dict, real: bool, run: _Run) -> None:
    """gripper/1_pick_place.py와 같은 순서: 접속, 그리퍼 접속, 홈 확인, 그리퍼 열기, 경유점 6개, 홈 복귀. Enter 확인은 화면에서 이미 받았다."""
    move_path, gripper_io = mods
    robot_io, path, limits = move_path.robot_io, p["path"], p["limits"]
    robot = gripper = None
    try:
        robot = robot_io.connect(real, limits)
        run.where = "그리퍼 연결"
        gripper = connect_gripper(real, limits, robot, p["root"], p["cls"])
        steps = {GRIP_AT: (gripper.grip, True), RELEASE_AT: (gripper.release, False)}
        run.where = "홈 포즈 확인"
        robot_io.require_home(robot, limits)
        home_now = robot.tool_pose()
        gripper.release()
        run.started = True
        run.lap()
        for n, (name, pose, speed) in enumerate(path, 1):
            run.where = f"경유점 {n}({name})로 가는 중"
            start = time.monotonic()
            robot_io.move_to(robot, limits, pose, speed, xy_free=n >= move_path.PLACE_FROM)
            run.legs.append(time.monotonic() - start)
            run.lap()
            if n in steps:
                switch, after = steps[n]
                if n == RELEASE_AT and p["slot"]["key"] is not None:  # 제자리(None)는 놓을 곳을 쓰지 않는다. 여기서부터 자리에 물체가 있다. 여는 도중이나 돌아오다 멈춰도 그 자리에 또 놓지 않게 먼저 적는다
                    _write_used(p["root"], [*read_used(p["root"]), p["slot"]["key"]])
                switch()
                run.do_on = after
                run.on_n, run.off_n = (n, run.off_n) if after else (run.on_n, n)
                time.sleep(gripper_io.GRIP_WAIT_S)
                run.wait_ok = gripper.settled(gripper_io.GRIP_WAIT_S) and run.wait_ok
                run.lap()
        if p["look"] is not None:
            run.where = "놓은 자리 위에서 찍는 중"
            run.look = p["look"](_settled_pose(robot, robot_io.to_flange(limits, path[-1][1])), robot.joints_deg(), home_now)
        run.where = "홈 포즈로 돌아오는 중"
        robot_io.move_home(robot, limits, xy_free=True)  # 6번(놓을 곳 위)은 작업 범위 X, Y 밖일 수 있다
        run.lap()
        run.done = True
    except (robot_io.SafetyError, SystemExit) as e:
        run.error = _stop_message(run, str(e))
    finally:
        if gripper is not None:
            gripper.disconnect()
        if robot is not None:
            robot.close()


def _stop_message(run: _Run, why: str) -> str:
    """gripper/1_pick_place.py와 같은 멈춤 문구. 첫 이동 전이면 그리퍼를 안 바꿨고, 이동 중이면 그리퍼를 그대로 둔다."""
    if not run.started:
        again = "위 안내대로 한 뒤 촬영부터 다시 실행합니다" if run.where == "홈 포즈 확인" else "원인을 해결한 뒤 다시 실행합니다"
        return f"안전 검사: {why}\n{run.where}에서 멈췄습니다. 첫 이동 전이라 DO는 바뀌지 않았습니다. {again}."
    state = "DO가 켜진 채" if run.do_on else "DO가 꺼진 채"
    # 켜진 채면 물체를 잡고 있다. 그대로 다시 실행하면 시작할 때 촬영 대기 자세에서 그리퍼를 열어 물체가 떨어진다
    todo = "끝단을 놓을 곳이나 작업대 위 낮은 곳으로 옮기고, I/O 화면에서 그리퍼 DO 네 개를 모두 끈 다음 열기 DO를 켜서 그리퍼를 엽니다(닫기 DO만 끄는 것으로는 열리지 않습니다). 물체를 치우고 끝단을 SAFE_Z_MM 높이로 올린 뒤" if run.do_on else "끝단을 SAFE_Z_MM 높이로 올린 뒤"
    return (
        f"안전 검사: {why}\n강사가 펜던트로 {todo} 처음부터 다시 실행합니다.\n"
        f"{run.where}에 {state} 멈췄습니다. 다음 동작으로 가지 않고 DO도 바꾸지 않습니다."
    )


def _write_log(p: dict, real: bool, run: _Run) -> None:
    """실행마다 app_log.csv에 한 줄. 첫 이동 전에 멈춘 실행은 남기지 않는다(gripper와 같다)."""
    path = _dirs(p["root"])[4] / "app_log.csv"
    target, raw, spot = p["target"], p["raw"], p["spot"]
    row = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "mode": "real" if real else "practice", "class": p["cls"],
        "slot": p["slot"]["name"], "object_x_mm": round(target["x_mm"], 3), "object_y_mm": round(target["y_mm"], 3),
        "raw_x_mm": raw["x_mm"], "raw_y_mm": raw["y_mm"], "offset_dx_mm": round(target["x_mm"] - raw["x_mm"], 3),
        "offset_dy_mm": round(target["y_mm"] - raw["y_mm"], 3), "grip_z_mm": p["path"][GRIP_AT - 1][1].z_mm,
        "place_x_mm": spot["x_mm"], "place_y_mm": spot["y_mm"], "expected_total_s": p["expected_s"],
        "actual_total_s": round(sum(run.legs[1:]), 1) if real else "", "do_on_waypoint": run.on_n, "do_off_waypoint": run.off_n,
        "completed": str(run.done).lower(), "result": "완주" if run.done else f"중단: {run.where}", "wait_ok": str(run.wait_ok).lower(),
        "overrides": ";".join(f"{k}={v}" for k, v in p["overrides"].items()),
    }
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, LOG_HEADER)
        if new:
            writer.writeheader()
        writer.writerow(row)


def _inputs_changed(move_path: ModuleType, p: dict) -> str:
    """plan이 읽은 base_target.json, offset.json이 없어졌거나 값이 바뀌었으면 그 이유, 그대로면 빈 문자열.

    plan 뒤에 robot/1_save_home.py real을 실행하면 두 파일을 지운다. 그 전에 만든 경로로 실제 로봇이 움직이지 않게 execute가 다시 읽는다.
    """
    _, robot_dir, _, _, _ = _dirs(p["root"])
    try:
        same = move_path.read_json(robot_dir / "base_target.json", "robot/2_to_base.py를 먼저 실행하세요.") == p["raw"] and (p["nooffset"] or _read_offset(move_path, robot_dir, True) == p["offset"])
    except SystemExit as e:
        return str(e)
    return "" if same else STALE

def execute(token: str, real: bool, root: Path | None = None) -> dict:
    """마지막 plan의 확인 번호와 같고 아직 안 쓴 번호일 때만 로봇을 움직인다. 아니면 로봇 함수를 하나도 부르지 않는다.

    번호는 이 호출에서 바로 버린다(실패해도 다시 plan해야 한다). 5번에서 그리퍼를 열 때 그 자리에 물체를 놓았다고 적는다(뒤에 멈춰도 남는다).
    """
    p = _latest
    if not p or p["used"] or not token or token != p["token"] or p["real"] != real:
        return {"ok": False, "reason": MISMATCH, "completed": False, "slot": None}
    p["used"] = True
    if root is None:
        root = p["root"]
    p = {**p, "root": root}
    try:
        mods = (_load_move_path(root), _load_gripper_io(root))
    except SystemExit as e:
        return {"ok": False, "reason": str(e), "completed": False, "slot": p["slot"]}
    changed = _inputs_changed(mods[0], p) if real else ""
    if changed:
        return {"ok": False, "reason": f"{changed} 로봇은 움직이지 않았습니다.", "completed": False, "slot": p["slot"]}
    run = _Run()
    _drive(mods, p, real, run)
    if run.started:
        _write_log(p, real, run)
    obj = {"name": p["cls"], "x_mm": p["target"]["x_mm"], "y_mm": p["target"]["y_mm"]}  # 로봇이 가려던 물체 자리(오프셋을 더한 값)
    return {"ok": run.done, "reason": run.error or "", "completed": run.done, "slot": p["slot"], "legs_s": [round(s, 2) for s in run.legs], "laps_s": run.laps, "look": run.look, "object": obj}


def erase_object(color: np.ndarray, depth: np.ndarray, floor_depth, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """연습 장면에서 mask 영역을 바닥으로 지운다. depth는 floor_depth(장면과 같은 크기 배열이나 숫자 하나)로, color는 mask 밖 색의 중앙값으로 채운다.

    입력은 바꾸지 않고 새 배열을 돌려준다. 가정: mask 밖 대부분이 바닥이다(다른 물체가 많으면 중앙값이 어긋난다).
    """
    inside = np.asarray(mask).astype(bool)
    if inside.all():
        raise ValueError("마스크가 화면 전체라 바닥 색을 알 수 없습니다.")
    new_color = color.copy()
    new_color[inside] = np.median(color[~inside], axis=0).astype(color.dtype)
    return new_color, np.where(inside, floor_depth, depth).astype(depth.dtype)
