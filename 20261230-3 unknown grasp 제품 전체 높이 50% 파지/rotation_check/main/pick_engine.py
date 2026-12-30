"""정렬 앱이 쓰는 로봇·그리퍼 연결, 설정 읽기, 모델 팔 도달 검사. tray_run.py와 rotation_check_app.py가 부른다. 단독 실행 없음."""

import contextlib
import importlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np


ROOT = Path(__file__).resolve().parent.parent  # rotation_check 폴더. robot, motion, gripper, main이 이 아래에 있다. 시험에서는 root 인자로 바꾼다
GRIP_AT = 2  # 이 경유점에 도착하면 그리퍼를 닫는다 (집는 높이). gripper/1_pick_place.py와 같다
RELEASE_AT = 5  # 이 경유점에 도착하면 그리퍼를 연다 (놓는 높이)
POSE_SETTLE_S = 2.0  # 도착 신호 뒤 로봇이 보고하는 자세가 따라올 때까지 기다리는 한도(s)
POSE_TOL_MM = 2.0
SETTING_KEYS = ("SAFE_Z_MM", "DOWN_MM", "JAW_OFFSET_FROM_TOOL_X_DEG", "WRIST_RZ_RANGE_DEG")
TURN_DEG_S = 20.0  # 제자리 돌리기의 회전 속도 상한(°/s). 놓을 곳으로 옮기며 도는 속도(60°를 약 2.7 s)와 비슷하다

_modules: dict[Path, ModuleType] = {}  # shortcut: 한 번 불러온 robot·motion·gripper 모듈은 앱을 다시 켜기 전까지 다시 읽지 않는다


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


def _read_offset(move_path: ModuleType, robot_dir: Path, real: bool) -> dict | None:
    path = robot_dir / "offset.json"
    if not path.exists():  # gripper/1_pick_place.py와 같다. 보정 없이(dx 0, dy 0) 간다. 준비 점검 M7이 경고로 알린다
        return None
    offset = move_path.read_json(path, "robot에서 오프셋을 다시 만드세요.")
    if real and offset.get("practice") is not False:
        raise SystemExit("../robot/offset.json이 연습 값입니다. 실제 로봇으로 robot에서 잰 offset.json으로 바꾸세요.")
    move_path.check_offset(offset)
    return offset


def _load_grasp_check(root: Path | None) -> ModuleType:
    _, _, _, gripper_dir, main_dir = _dirs(root)
    key = (gripper_dir / "grasp_check.py").resolve()
    if key not in _modules:
        if not key.exists():
            raise SystemExit("gripper/grasp_check.py가 없습니다. gripper 폴더를 main 옆에 두세요.")
        _modules[key] = _load_file(f"_main_grasp_check_{len(_modules)}", key, main_dir)
    return _modules[key]


def _turn_speed(speed: float, before, after) -> float:
    """before에서 after로 가는 동안 손목이 TURN_DEG_S보다 빨리 돌지 않게 낮춘 속도(mm/s)."""
    turn = abs(after.rotation_deg[2] - before.rotation_deg[2])
    far = math.dist((before.x_mm, before.y_mm, before.z_mm), (after.x_mm, after.y_mm, after.z_mm))
    return min(speed, far * TURN_DEG_S / max(turn, 1e-6))


def _settled_pose(robot, goal):
    """로봇이 보고하는 플랜지 자세. 완료 신호보다 늦게 갱신될 수 있어 goal 가까이 올 때까지 기다린다. 끝내 다르면 None."""
    deadline = time.monotonic() + POSE_SETTLE_S
    while time.monotonic() < deadline:
        time.sleep(0.3)  # 멈춘 뒤 흔들림도 가라앉힌다
        now = robot.tool_pose()
        if math.dist((now.x_mm, now.y_mm, now.z_mm), (goal.x_mm, goal.y_mm, goal.z_mm)) <= POSE_TOL_MM:
            return now
    return None
