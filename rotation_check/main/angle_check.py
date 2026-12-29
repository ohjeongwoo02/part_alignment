"""찍을 때의 플랜지 자세와 관절값에서 카메라 자리를 구한다.

카메라는 손목에 있지만 6번 축을 따라 돌지 않는다(robot/1_save_home.py load_flange_cam). tray_run.py가 부른다. 단독 실행 없음.
"""

import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np

TABLE_TOL_MM = 8.0  # 사진 속 작업대 높이가 홈 사진과 이보다 다르면 카메라 자리가 틀린 것이라 재지 않는다


def load_save_home(robot_dir: Path):
    sys.path.insert(0, str(robot_dir.resolve()))
    spec = importlib.util.spec_from_file_location("_main_save_home", robot_dir / "1_save_home.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HAND_EYE_PATH = robot_dir / "eye_in_hand.json"
    return module


def camera_pose(save_home, flange, joints, home_now=None, home_saved=None) -> np.ndarray:
    """플랜지 자세와 관절값에서 카메라 → 베이스 4×4.

    펜던트의 TCP 길이가 홈 포즈를 저장한 뒤 바뀌면 로봇이 같은 관절값에서 다른 높이를 보고한다(12/28 실측: 225 → 258 mm).
    홈 포즈에서 지금 보고한 자세(home_now)와 저장한 자세(home_saved)를 주면 그 차이를 되돌려, 홈 사진과 같은 좌표로 맞춘다."""
    fix = np.eye(4) if home_now is None else np.linalg.inv(save_home.pose_matrix(home_now)) @ save_home.pose_matrix(home_saved)
    with contextlib.redirect_stdout(io.StringIO()):  # 부를 때마다 안내를 찍는다
        return save_home.pose_matrix(flange) @ fix @ save_home.load_flange_cam(joints)
