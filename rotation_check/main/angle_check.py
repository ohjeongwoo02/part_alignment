"""시연 앱 「각도 확인」 — 지우개를 놓은 뒤 카메라를 바로 위에 세울 자리를 정하고, 거기서 찍은 depth로 놓인 각도를 잰다.

- 카메라는 손목에 있지만 6번 축을 따라 돌지 않는다. 그래서 카메라 자리는 찍을 때의 플랜지 자세와 6번 축 각도로 계산한다(robot/1_save_home.py load_flange_cam)
- 그리퍼가 물체 바로 위에 있으면 턱이 물체를 가린다. 그래서 그리퍼가 아니라 카메라가 물체 바로 위에 오게 비켜 선다
- 각도는 베이스 X축에서 잰 물체 긴 변의 방향이다(robot yaw_base_deg와 같은 기준). 모델을 쓰지 않고 윗면 점을 감싼 가장 작은 사각형으로 잰다
단독 실행: python angle_check.py   마지막 vision 사진(홈 포즈)의 목표 물체로 자체 점검한다. 로봇과 카메라를 쓰지 않는다
"""

import contextlib
import importlib.util
import io
import math
import sys
from pathlib import Path

import cv2
import numpy as np

LOOK_PX = (640, 330)  # 물체 가운데가 찍힐 픽셀. 사진 아래쪽에는 그리퍼가 찍혀서 가운데보다 조금 위로 둔다
NEAR_CAMERA_MM = 250.0  # 이보다 가까운 점은 사진에 찍힌 그리퍼다(gripper/grasp_check.py와 같은 값)
SEARCH_MM = 70.0  # 놓은 자리에서 이 거리 안에서만 물체를 찾는다
RISE_MM = 10.0  # 작업대보다 이만큼 높은 점을 물체로 본다
ABOVE_MM = 20.0  # 물체 윗면보다 이만큼 넘게 높은 점은 옆에 떠 있는 그리퍼 턱이다
FACE_MM = 6.0  # 가장 높은 곳에서 이 깊이까지를 윗면으로 본다(옆면이 보이는 쪽으로 각도가 끌려가지 않게)
TABLE_TOL_MM = 8.0  # 사진 속 작업대 높이가 홈 사진과 이보다 다르면 카메라 자리가 틀린 것이라 재지 않는다
MIN_POINTS = 2000  # 윗면 점이 이보다 적으면 재지 못한 것으로 본다
MIN_RATIO = 1.15  # 긴 변 / 짧은 변이 이보다 작으면 긴 방향을 정하지 못한다


def half_turn(deg: float) -> float:
    """긴 변 각도의 차이를 [−90, 90)으로 접는다(180° 돌려도 같은 모양이다)."""
    return (deg + 90.0) % 180.0 - 90.0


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


def look_xy(camera_at, k: dict, spot_xy: tuple[float, float], top_z: float) -> tuple[float, float]:
    """손가락 끝을 어디에 두면 물체(spot_xy, 윗면 top_z)가 LOOK_PX에 찍히는지. camera_at(x, y)는 손가락 끝이 거기 있을 때의 카메라 → 베이스."""
    ray = np.array([(LOOK_PX[0] - k["cx"]) / k["fx"], (LOOK_PX[1] - k["cy"]) / k["fy"], 1.0])
    xy = np.array(spot_xy, dtype=float)
    for _ in range(12):
        t = camera_at(*xy)
        d = t[:3, :3] @ ray
        miss = np.array(spot_xy) - (t[:3, 3] + d * (top_z - t[2, 3]) / d[2])[:2]
        xy = xy + miss
        if np.hypot(*miss) < 1.0:
            return float(xy[0]), float(xy[1])
    raise SystemExit("카메라를 놓은 자리 바로 위에 세울 자리를 찾지 못했습니다. 로봇은 움직이지 않았습니다.")


def measure(depth: np.ndarray, k: dict, t: np.ndarray, spot_xy: tuple[float, float], table_z: float, top_z: float) -> dict:
    """놓은 자리 둘레에서 물체를 찾아 {yaw_deg, x_mm, y_mm, box_px}를 돌려준다. 재지 못하면 SystemExit."""
    v, u = np.nonzero(np.isfinite(depth) & (depth >= NEAR_CAMERA_MM))
    z = depth[v, u].astype(float)
    p = np.stack([(u - k["cx"]) * z / k["fx"], (v - k["cy"]) * z / k["fy"], z]).T @ t[:3, :3].T + t[:3, 3]
    table = np.median(p[p[:, 2] < np.percentile(p[:, 2], 50), 2])  # 사진의 절반 넘게가 작업대다
    if abs(table - table_z) > TABLE_TOL_MM:
        raise SystemExit(f"사진 속 작업대 높이가 홈에서 잰 값과 {table - table_z:+.0f} mm 달라 각도를 믿을 수 없습니다. 카메라 자리나 펜던트 TCP 설정이 바뀌었는지 보세요.")
    keep = (np.hypot(p[:, 0] - spot_xy[0], p[:, 1] - spot_xy[1]) <= SEARCH_MM) & (p[:, 2] > table_z + RISE_MM) & (p[:, 2] < top_z + ABOVE_MM)
    mask = np.zeros(depth.shape, np.uint8)
    mask[v[keep], u[keep]] = 1
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    if len(stats) < 2:
        raise SystemExit("놓은 자리에서 지우개를 찾지 못했습니다.")
    keep &= labels[v, u] == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    p = p[keep]
    face = p[np.abs(p[:, 2] - np.percentile(p[:, 2], 95)) < FACE_MM]
    if len(face) < MIN_POINTS:
        raise SystemExit("지우개 윗면의 depth가 모자라 각도를 재지 못했습니다.")
    box = cv2.boxPoints(cv2.minAreaRect(face[:, :2].astype(np.float32)))
    a, b = box[1] - box[0], box[2] - box[1]
    long, short = (a, b) if np.hypot(*a) >= np.hypot(*b) else (b, a)
    if np.hypot(*long) < MIN_RATIO * np.hypot(*short):
        raise SystemExit("지우개의 긴 방향을 정하지 못했습니다. 세워졌거나 일부가 가려졌는지 보세요.")
    cam = (np.c_[box, np.full(4, face[:, 2].mean())] - t[:3, 3]) @ t[:3, :3]
    return {
        "yaw_deg": half_turn(math.degrees(math.atan2(long[1], long[0]))), "x_mm": float(box[:, 0].mean()), "y_mm": float(box[:, 1].mean()),
        "size_mm": (float(np.hypot(*long)), float(np.hypot(*short))),
        "box_px": np.stack([cam[:, 0] / cam[:, 2] * k["fx"] + k["cx"], cam[:, 1] / cam[:, 2] * k["fy"] + k["cy"]], axis=1),
    }


def draw(color: np.ndarray, found: dict, k: dict, t: np.ndarray, want_deg: float, top_z: float) -> np.ndarray:
    """잰 사각형(주황)과 원하는 방향(초록 선)을 사진에 그린다."""
    out = color.copy()
    cv2.polylines(out, [found["box_px"].round().astype(np.int32)], True, (0, 120, 255), 4)
    a = math.radians(want_deg)
    ends = np.array([[found["x_mm"] + s * 50 * math.cos(a), found["y_mm"] + s * 50 * math.sin(a), top_z] for s in (-1, 1)])
    cam = (ends - t[:3, 3]) @ t[:3, :3]
    px = [(round(c[0] / c[2] * k["fx"] + k["cx"]), round(c[1] / c[2] * k["fy"] + k["cy"])) for c in cam]
    cv2.line(out, px[0], px[1], (0, 200, 0), 4)
    return out


def main() -> None:
    import json

    code = Path(__file__).resolve().parent.parent
    read = lambda name: json.loads((code / name).read_text(encoding="utf-8"))
    k, t, robot, target = read("robot/intrinsics.json"), np.array(read("robot/T_base_cam.json")["T_base_cam"]), read("robot/robot.json"), read("vision/target.json")
    save_home = load_save_home(code / "robot")
    pose = robot["home_tool_pose"]
    again = camera_pose(save_home, save_home.robot_io.Pose(*pose[:3], tuple(pose[3:])), robot["home_joints_deg"])
    assert np.abs(again - t).max() < 0.1, "홈 포즈에서 계산한 카메라 자리가 T_base_cam.json과 다르다"
    depth = cv2.imread(str(code / "vision" / target["depth"]), cv2.IMREAD_UNCHANGED)
    c = t[:3, :3] @ np.array([(target["u"] - k["cx"]) * target["z_mm"] / k["fx"], (target["v"] - k["cy"]) * target["z_mm"] / k["fy"], target["z_mm"]]) + t[:3, 3]
    found = measure(depth, k, t, (c[0], c[1]), read("robot/base_target.json")["table_z_mm"], c[2])
    print(f"통과: 카메라 자리 일치. {target['name']} 각도 {found['yaw_deg']:.1f}°, 크기 {found['size_mm'][0]:.0f} × {found['size_mm'][1]:.0f} mm")


if __name__ == "__main__":
    main()
