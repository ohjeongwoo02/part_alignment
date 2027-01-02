"""시연 앱 「여러 부품 정렬」의 촬영과 로봇 이동 — 각도 계산은 tray_angle.py가 한다.

  shoot   촬영 대기 자세에서 한 장 찍어 부품을 모두 찾고, 등록한 특이점이 있으면 바로 잰다. 로봇은 움직이지 않는다
  pick    사진에서 누른 면을 특이점으로 등록하고 같은 사진의 부품을 모두 잰다
  plan    잰 부품을 집어 돌려 놓는 경로를 만들고 검사한다. 로봇은 움직이지 않는다
  run     **로봇이 움직인다.** 잰 부품을 먼저 모두 놓는 위치로 옮기고, 못 잰 부품은 하나씩 카메라를 수직 위로 옮겨 다시 찍은 뒤 재어지면 옮긴다. 부품을 놓을 때마다 카메라를 그 부품 바로 위로 옮겨 다시 찍어 놓인 각도를 확인하고, 못 잰 것만 촬영 대기 자세에서 한 번 더 찍는다
- 등록한 부품이 아닌 것은 수직 위에서 다시 찍어도 모양이 다를 때만, 돌리지 않고 보관할 곳(tray_place.json의 other)에 놓는다. 가려져 못 잰 것과 사진 끝에 걸린 것은 그대로 둔다
- 놓을 각도는 특이점을 등록한 사진에서 그 특이점이 향하던 각도(reg["dir"])다
- 이동·검사는 robot/robot_io.py, 그리퍼는 gripper/gripper_io.py, 턱 자리 검사는 gripper/grasp_check.py를 그대로 쓴다. 높이와 속도는 pick_engine과 같다
- 화면의 좌표와 각도는 모두 사진 기준이다. 로봇에 보낼 때만 robot/grip_fix.json(사진과 로봇 좌표의 어긋남, 그리퍼 치우침)으로 바꾼다. 이때 offset.json은 쓰지 않는다
- 턱 방향, 그리퍼 가운데, 손끝 높이는 grip_touch.py가 부품 모양에서 정한다. 세 턱이 동시에 닿는 자리라 부품 가운데와 다를 수 있다
- 턱 자리에 옆 부품이 있으면 그 부품은 미루고, 옆 부품을 옮긴 뒤 다시 본다
- 카메라가 부품 바로 위로 가려면 손가락 끝이 약 135 mm 비켜 서야 한다. 팔이 닿는 자리 가운데 가장 바로 위에 가까운 곳을 쓴다
- 연습 모드는 가상 부품 사진과 연습 로봇·연습 그리퍼를 쓴다
결과: tray_angles.csv(부품마다 한 줄. 각도는 각도기 눈금. 전에 쓰던 tray_results.csv는 X+가 0°), tray_times.csv(단계마다 한 줄), captures/tray_after.png(놓은 뒤 사진), captures/tray.png, 등록 파일 parts/<이름>.json, 놓는 위치 설정 tray_place.json, 놓은 칸 captures/tray_used.json
"""

import base64
import builtins
import contextlib
import copy
import csv
import dataclasses
import json
import math
import re
import runpy
import secrets
import time
from datetime import datetime

import cv2
import numpy as np

import angle_check
import grip_touch
import history
import pick_engine
import shape_fit
import tray_angle

TOP_LIMIT_Z_MM = -10.0  # 부품 윗면이 이보다 높으면 카메라를 옮기지 않는다(옮길 때 손가락 끝 Z 40과 50 mm 차이. pick_engine의 규칙과 같다)
SPOT_STEP_MM = 20.0  # 카메라를 세울 자리를 이 간격으로 찾는다
VIEW_SLACK_PX = 120  # 꼭 맞는 자리가 없을 때 이만큼 벗어나는 것까지는 찍어 본다
VIEW_U, VIEW_V = (150, 1130), (230, 560)  # 다시 찍을 때 부품이 들어와야 할 픽셀 범위. 더 아래는 그리퍼와 그 그림자다
MOVED_MM = 10.0  # 다시 찍은 자리가 처음과 이보다 다르면 부품이 움직였거나 카메라 자리가 틀린 것이라 집지 않는다
TURN_MAX_DEG = 181.0  # 집어서 놓을 때까지 손목이 도는 한도. 어느 각도든 짧은 쪽으로 돌면 180° 안이다
TURN_SPLIT_DEG = 120.0  # 이보다 많이 돌면 가운데에 한 번 들러 나눠 돈다. 180° 가까이 한 번에 돌면 로봇이 반대로 돌 수 있다
TIP_MIN_MM = 10.0  # 손가락 끝을 작업대에서 이만큼은 띄운다. 12/29 실제 사진에서 깔아 둔 종이가 5.5 mm 들떠 있었다
HOLD_MIN_MM = 5.0  # 손가락 끝이 부품 윗면보다 적어도 이만큼 아래로 내려가야 집는다
FINGER_MM = 296.0  # 플랜지에서 손가락 끝까지(12/29 실제 장비, code/pick_align.py와 같은 값). robot.json의 tool_offset_mm은 펜던트 TCP가 바뀌면 틀려져 실제 장비에서는 이 값으로 다시 구한다
GRIPPER_DOS = (1, 0, 2, 3)  # 그리퍼 입력 1~4에 물린 DO. 0과 1이 서로 바뀌어 물려 있다(12/29 확인, code/pick_align.py와 같은 값). gripper_io.py의 값 대신 쓴다
OPEN_WAIT_S = (0.6, 1.4)  # 열기 신호를 두 번 보낸다. 첫 신호 뒤와 두 번째 신호 뒤에 기다리는 시간(12/30 실제 로봇에서 practice_code와 같은 값으로 확인)
GRIP_DEPTH = {"스텝모터": 13.0, "고정자": 16.0, "올덤": 9.0}  # 몸통 윗면에서 손끝까지 내려가는 깊이. 모터는 얕으면 놓을 때 떨어졌다(practice_code에서 12/30 실제로 맞춘 값). 고정자는 9보다 7 mm 더 깊게 잡기로 했다(12/31 실제로 얕아서)
TRAY_TOP_Z = -118.3  # 트레이 바닥 윗면의 로봇 높이. 12/30에 홈에서 잰 값(-116.3)보다 2 mm 낮춰 실제로 맞췄다. 잡을 자세의 사진으로 재면 카메라 보정이 어긋나 약 9 mm 낮게 나온다(12/31, -125.3)
FULL_PX = 5000  # 놓은 자리에 높은 점이 이보다 많으면 부품이나 손이 있다. 12/31 실측: 모터가 있으면 44000, 치우면 튀는 점만 1100~1200. 가장 작은 올덤도 약 20000이다
GRIPPER_LOW_MM = 90.0  # 놓은 자리를 볼 때 작업대에서 이보다 높은 점은 그리퍼다. 카메라로 볼 때 손끝은 작업대 위 약 119 mm이고 부품은 50 mm보다 낮다
CLEAR_MM = 70.0  # 혼자 이어서 할 때, 놓는 자리 가운데에서 이 거리 안에 물건이 없으면 치운 것으로 본다
CLEAR_LOOK_S = 0.5  # 치웠는지 보는 사진 사이의 간격
COUNT_S = 2  # 치운 것을 본 뒤 움직이기 전에 세는 초
MOVED_PX = 1500  # 두 사진에서 높이가 이 픽셀 수보다 많이 바뀌었으면 손이나 물건이 움직이는 중이다
CLOSE_WAIT_S = 3.0  # 닫기 신호 뒤 들기까지. 파지 5~7번은 속도가 느려 2초로는 덜 물린 채 든다
SETTLE_MM = 1.0  # 놓을 때 집은 높이보다 이만큼 위에서 놓는다(작업대에 누르지 않게)
# 놓는 위치 2×3칸. x, y는 첫 칸, step은 칸 간격, dz는 부품을 찍은 작업대보다 얼마나 높은지,
# preset은 JRT 파지 번호(고정자 5, 올덤 6, 스텝모터 7), tip은 집을 때 작업대에서 손가락 끝까지의 높이, count는 놓을 칸 수(1이면 한 개만 옮기는 시험)다.
# 기본 자리는 촬영 대기 자세의 사진에 보여서, 놓은 뒤 다시 찍으면 놓인 각도를 잴 수 있다. 실제 작업대에서 비어 있는지는 확인하지 않았다
# pick_*은 부품을 찾는 정사각형의 가운데와 한 변이고 한 변이 0이면 자동으로 정한다. other가 1이면 등록한 부품이 아닌 것을 other_x, other_y에 놓는다. other_dz는 그곳(통이면 테두리)이 작업대보다 얼마나 높은지다. tol은 양품으로 볼 각도 차이(°)다
PLACE = {"count": 1, "x": 300.0, "y": -20.0, "step": 100.0, "dz": 0.0, "preset": 6, "tip": 15.0, "pick_x": 300.0, "pick_y": -170.0, "pick_size": 0.0, "other": 0, "other_x": 180.0, "other_y": 20.0, "other_dz": 0.0, "tol": 2.0, "base": 0.0}
PLACE_RANGE = {"count": (1, 6), "x": (-650, 650), "y": (-650, 650), "step": (100, 150), "dz": (-10, 60), "preset": (1, 10), "tip": (0, 60), "pick_x": (100, 450), "pick_y": (-350, 400), "pick_size": (0, 300), "other": (0, 1), "other_x": (-650, 650), "other_y": (-650, 650), "other_dz": (-10, 60), "tol": (0.5, 10), "base": (-30, 30)}  # tip 0은 자동(몸통 높이의 절반)
PLACE_LABEL = {"count": "칸 수", "x": "1번 칸 X", "y": "1번 칸 Y", "step": "칸 간격", "dz": "높이 차이", "preset": "파지 번호", "tip": "손끝 높이(작업대에서, 0은 자동)",
               "pick_x": "잡을 자리 X", "pick_y": "잡을 자리 Y", "pick_size": "잡을 자리 한 변(0은 자동)", "other": "보관할 곳 쓰기", "other_x": "보관할 곳 X", "other_y": "보관할 곳 Y", "other_dz": "보관할 곳 높이", "tol": "허용 오차", "base": "0° 기준 보정"}
OTHER = -1  # 보관할 곳의 칸 번호. 통이 비었는지 묻지 않고 계속 넣는다(12/31). 대신 넣을수록 높은 데서 놓는다(_pile_z)
PILE_MM, PILE_MAX = 20.0, 2  # 이번 작업에서 통에 하나 넣을 때마다 이만큼 높은 데서 놓는다, 최대 몇 번까지 올리는지
SPEED_MIN = 20  # 고를 수 있는 가장 느린 속도(mm/s). 더 느리면 긴 이동이 robot.json의 timeout_s를 넘는다
STEP_NAMES = ("부품 위로 이동", "집는 높이로 내려가기", "들어 올리기", "놓을 자리 위로 이동하며 회전", "놓는 높이로 내려가기", "위로 올라가기")  # 경유점 1~6
CENTER_PARTS = ("고정자", "올덤")  # 중심 맞추기에 쓰는 둥근 부품
CENTER_MAX_MM = 15.0  # 이보다 크게 어긋나면 잘못 잡은 것으로 본다
OTHER_CLOSE_S = 3.5  # 파지 8번은 속도 60%라 끝까지 1.7초쯤이다(76 mm ÷ (75.8 mm/s × 60%)). 신호가 늦는 것까지 넣은 값. JRT 프로그램에서 8번 속도를 낮추면 늘린다
DEEPER_MM = 6.0  # 놓친 물건을 다시 집을 때 더 내려가는 깊이
OTHER_PRESET = 8  # 이름을 모르는 물건을 집는 JRT 파지 번호. 거의 끝까지 오므리는 위치라 크기를 몰라도 닿을 때까지 오므리고 토크 한도에서 멈춘다(12/31 저장: 3.80 mm, 속도 60%, 토크 40%)
BIG_MM = 72.0  # 긴 쪽이 이보다 긴 덩어리는 부품 하나가 아니다. 가장 큰 스텝모터가 약 62 mm
COVERED_MIN = 0.5  # 큰 덩어리를 아는 부품들로 이만큼 채울 수 있으면 부품끼리 붙은 것으로 본다. 실제 인형 사진은 0.2 이하, 붙은 부품은 0.95 이상
CALM_WAIT_S = 20  # 틀어진 부품을 다시 집기 전에 움직임이 멎기를 기다리는 가장 긴 시간
STILL_LOOKS, LOOK_AGAIN_S = 8, 10.0  # 놓은 부품을 치웠는지 3D로 볼 때: 사진이 이만큼 이어서 같으면 멎은 것으로 보고, 움직임이 없어도 이 간격(초)으로 한 번씩 본다
HAND_MM, CHANGED_PX = 12.0, 1500  # 높이가 이보다 많이 다른 곳이 이 픽셀 수를 넘으면 손이 있거나 부품이 옮겨진 것으로 본다
NEAR_GAPS_MM = (12.0, 8.0, 5.0)  # 벌린 손가락과 옆 부품 사이에 둘 거리. 로봇이 3 mm쯤 빗나가므로 5보다 가까우면 집지 않는다
REDO_MAX = 10  # 틀어진 부품 하나를 다시 맞추는 횟수로 고를 수 있는 가장 큰 값
SAME_PART_MM = 25.0  # 다시 찍은 사진에서 이 거리 안의 것을 같은 부품으로 본다
FAKE_TABLE_Z = -119.0  # 연습 사진의 작업대 높이(12/28 실제 사진에서 잰 값)
CLOUD_STEP = 2  # 3D 화면에는 가로세로 이 간격의 픽셀만 보낸다
ARM_MM = 700.0  # X, Y는 이 안이면 막지 않는다(HCR-3A 팔 길이보다 크다). 갈 수 있는지는 팔이 닿는지와 _line_problem이 정한다. robot.json의 X, Y 작업 범위는 쓰지 않는다(2026-12-30 결정)
COLUMN_MM = 126.0  # 손끝이 지나는 직선이 로봇 몸통 가운데에서 이보다 가까우면 가지 않는다. 지금까지 쓰던 작업 범위의 X 최소와 같다
HOME_COLUMN_MM, HOME_LOW_Z_MM = 100.0, -20.0  # 촬영 대기 자세로 관절 이동하는 길에서 손끝이 이보다 몸통에 가깝거나 낮아지면 가지 않는다
# 부품을 찾는 영역(사진 좌표 mm)은 이 직사각형에서 놓을 칸 둘레를 뺀 것이다(Tray._pick_area). 촬영 대기 자세에서 카메라에 찍히는 범위라 팔이 닿아도 더 넓힐 수 없다. 12/28·12/29 실제 깊이 사진은 Y −300까지 찍혔고, 부품이 잘리지 않게 20 mm 뺐다
SEEN_AREA = ((210.0, 390.0), (-280.0, 60.0))
TRAVEL_Z_MM = 0.0  # 교시한 자세를 쓸 때 옮기는 높이(손끝 Z). 트레이의 먼 칸은 Z 20 위에서 팔이 닿지 않는다. 작업대 위 약 119 mm라 부품(36)과 보관 통(42)보다 높다
TRAY_EDGE_MM = 10.0  # 트레이 모서리에서 이만큼 밖까지 부품을 찾는다
TABLE_NEAR_MM = 12.0  # 잡을 자세 사진의 작업대 높이가 FAKE_TABLE_Z와 이보다 다르면 카메라 자리가 틀린 것으로 본다
SLOT_CLEAR_MM = 80.0  # 칸 가운데에서 영역까지. 반지름 20 mm인 부품이 영역 안에 다 들어오면 칸과 100 mm(PLACE_RANGE의 step) 떨어진다
PICK_MIN_MM = 60.0  # 칸을 빼고 남은 변이 이보다 짧으면 쓰지 않는다. 한 칸이면 어디에 두어도 80 mm는 남으므로 칸이 영역에 들어가지 않는다
NAME = re.compile(r"[0-9A-Za-z가-힣_-]{1,30}")


def taught(app) -> dict | None:
    """main/taught_poses.json에 교시한 세 자세. 실제 장비에서만 쓴다. 없으면 None이고 robot.json의 촬영 대기 자세를 쓴다."""
    path = app.root / "main" / "taught_poses.json"
    if not app.real or not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not all(n in data for n in ("잡을 자세", "놓을 자세", "보관할 자세")) or "tray" not in data["잡을 자세"]:
            return None  # 아직 다 교시하지 않았다
        assert all(len(data[n]["joints_deg"]) == 6 for n in ("잡을 자세", "놓을 자세", "보관할 자세")) and np.shape(data["잡을 자세"]["tray"]) == (4, 2)
        return data | {"release_z": FAKE_TABLE_Z + float(data["보관할 자세"]["release_above_table_mm"])}
    except (ValueError, KeyError, TypeError, AssertionError):
        raise SystemExit("main/taught_poses.json을 읽지 못했습니다. 자세를 다시 교시하세요. 로봇은 움직이지 않았습니다.") from None


def load_limits(app, io):
    """robot.json. 교시한 자세가 있으면 「잡을 자세」를 촬영 대기 자세로 쓰고 그리퍼는 수직(rx 180, ry 0)으로 세운다."""
    limits, poses = io.load_limits(app.root / "robot" / "robot.json"), taught(app)
    if poses is None:
        return limits
    view = pick_engine._load_robot_view(app.root)
    dh, joints = view.load_dh(), tuple(poses["잡을 자세"]["joints_deg"])
    # 저장한 홈의 (관절값, 로봇이 알려 준 자세) 한 쌍으로 모델과 로봇의 차이를 구해 잡을 자세에 옮긴다
    at = view.link_frames(dh, joints)[6] @ np.linalg.inv(view.link_frames(dh, limits.home_joints_deg)[6]) @ view.pose_matrix(view.pose6(limits.home_pose))
    x, y, z, rx, ry, rz = view.matrix_pose(at)
    (xs, ys, (low, _)) = limits.workspace_mm
    return dataclasses.replace(limits, home_joints_deg=joints, home_pose=io.Pose(x, y, z, (rx, ry, rz)), tool_rotation_deg=(180.0, 0.0, rz), workspace_mm=(xs, ys, (low, TRAVEL_Z_MM)))


def run_options(body: dict, top: float) -> tuple[int, float]:
    """화면에서 고른 (다시 맞출 횟수, 옮기는 속도 mm/s). top은 robot.json의 가장 빠른 속도. 범위 밖이면 로봇에 연결하기 전에 SystemExit."""
    redo, speed = body.get("redo", 1), body.get("speed", min(60.0, top))
    if isinstance(redo, bool) or not isinstance(redo, int) or not 0 <= redo <= REDO_MAX:
        raise SystemExit(f"다시 맞추는 횟수는 0에서 {REDO_MAX} 사이로 고르세요. 로봇은 움직이지 않았습니다.")
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not SPEED_MIN <= speed <= top:
        raise SystemExit(f"로봇 속도는 {SPEED_MIN}에서 {top:g} mm/s 사이로 고르세요. 로봇은 움직이지 않았습니다.")
    return redo, speed


def _beep() -> None:
    """움직이기 전에 소리로 알린다. 윈도우에서만 난다."""
    try:
        import winsound

        winsound.Beep(1200, 150)
    except (ImportError, RuntimeError):
        pass


class Tray:
    def __init__(self, app) -> None:
        self.app, self.main_dir = app, app.root / "main"
        self.reg: dict | None = None
        self.name = ""  # 저장했거나 불러온 등록 이름
        self.scene: dict | None = None
        self.color = None
        self.tried = []
        self.dropped, self.hint = 0, ""
        self.slot_seen = None  # 놓은 부품을 치웠는지 찍어 본 결과. n은 찍은 횟수
        self.seen = self.calm = None  # 놓은 자리에서 찾은 부품과, 그때의 3D 사진(다시 맞출 때 쓴다)
        self.picked = None  # (부품, 등록): 지금 사진에서 고른 면
        self.results: list[dict] = []
        self.steps: list[dict] = []  # 걸린 시간 [{name, s, run}]. run은 로봇이 움직인 단계인지
        self.after = False  # 놓은 뒤 찍은 사진이 있는지
        self.poses: list[tuple] = []  # 연습: 가상 부품이 놓인 자리
        self.fake_name = "스텝모터"
        self.rng = np.random.default_rng()
        self.job: dict = {}  # 마지막 plan: {token, steps}. run이 한 번 쓰면 버린다
        self.gone: set[int] = set()  # 이미 옮긴 부품의 번호(0부터). 턱 자리를 볼 때 뺀다
        self.running = ""  # 로봇이 지금 하는 일. 화면이 1초마다 읽는다
        self.camera = None  # 로봇이 움직이는 동안 열어 두는 카메라 (카메라, 찍는 함수)
        self.done = {"put": 0, "other": 0}  # 「시작」을 누른 뒤 옮긴 수. 여러 번 다시 찍어도 이어서 센다
        self.halt = False  # 「정지」를 눌렀는지. 옮기던 부품까지 하고 멈춘다
        self.cells_for, self.cells = None, []

    # ---------- 화면에 주는 값 ----------

    def state(self, _body: dict | None = None) -> dict:
        reg = self.reg and {n: float(self.reg[n]) for n in tray_angle.FEATURE} | {"shape": "shape" in self.reg, "tilt": self.reg.get("tilt"), "edge": self.reg.get("edge"), "photo": self.reg["photo"], "photo_old": self.reg.get("photo_old", False), "goal": self._goal()}
        return {
            "ok": True, "real": self.app.real, "show_deg": 90.0 + self._place()["base"], "name": self.name, "names": sorted(f.stem for f in (self.main_dir / "parts").glob("*.json")), "reg": reg,
            "photo": self.scene is not None, "pick_area": self._pick_area(), "seen": self._seen(), "flat": self.scene["flat"] if self.scene else None, "results": self.results, "steps": self.steps, "after": self.after, "slot_seen": self.slot_seen, "speed_range": [SPEED_MIN, self._speed_top()], "running": self.running, "done": self.done, "busy": self.app.lock.locked(), "place": self._place(), "place_labels": PLACE_LABEL, "place_ranges": PLACE_RANGE, "used": self._used(), "fakes": list(tray_angle.FAKE_FACE), "halt": self.halt,
            **self._cells(), "taught": self._taught_times(),
        }

    def _taught_times(self) -> dict:
        """세 자세를 언제 저장했는지. 저장한 적이 없으면 없다. tray는 트레이 모서리를 정했는지다."""
        path = self.main_dir / "taught_poses.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            return {n: {"time": q.get("time", ""), "up": q.get("above_table_mm"), "xy": q.get("photo_xy"), "tray": "tray" in q} for n, q in data.items()}
        except (ValueError, AttributeError):
            return {}

    def _cells(self) -> dict:
        """잡을 트레이의 네 모서리 tray와 네 칸 cells. 칸은 사진에서 보이는 순서(왼쪽 위, 오른쪽 위, 왼쪽 아래, 오른쪽 아래)이고 box는 사진 픽셀 (왼쪽, 위, 폭, 높이)다."""
        poses = taught(self.app)
        (x0, x1), (y0, y1) = self._pick_area() if poses is None else ((0, 0), (0, 0))
        tray = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] if poses is None else poses["잡을 자세"]["tray"]
        key = (tray, poses and poses["잡을 자세"]["joints_deg"])
        if key != self.cells_for:
            k, t = self.app._camera()
            at = lambda a, b: (1 - a) * ((1 - b) * p[0] + b * p[3]) + a * ((1 - b) * p[1] + b * p[2])
            p, cells = np.array(tray, float), []
            for a, b in ((0, 0), (0, 0.5), (0.5, 0), (0.5, 0.5)):
                uv = np.array([tray_angle.to_pixel({"k": k, "t": t, "table_z": FAKE_TABLE_Z}, *at(a + i, b + j), 0.0) for i, j in ((0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5))])
                x, y = at(a + 0.25, b + 0.25)
                cells.append({"x": float(x), "y": float(y), "box": [int(v) for v in (*uv.min(0), *(uv.max(0) - uv.min(0)))]})
            cells.sort(key=lambda q: q["box"][1])
            self.cells_for, self.cells = key, [q for row in (cells[:2], cells[2:]) for q in sorted(row, key=lambda q: q["box"][0])]
        return {"cells": self.cells, "tray": tray}

    def _goal(self) -> float:
        """놓을 각도. 따로 정하지 않았으면 등록할 때 특이점이 향하던 각도다."""
        return self._real_goal(self.reg)

    def _real_goal(self, reg: dict) -> float:
        """정한 목표 각도는 화면 눈금(용지, 컨베이어)의 값이라, 로봇 기준의 각도로 바꾼다. 따로 정하지 않은 새 부품은 등록할 때의 각도 그대로다."""
        if "goal" not in reg and "built_in" not in reg:
            return float(reg["dir"])
        return float(tray_angle.wrap(reg.get("goal", reg["dir"]) - self._place()["base"]))

    def cloud(self, _body: dict) -> dict:
        """3D 화면에 그릴 점. 사진에서 띄엄띄엄 고른 픽셀의 위치(mm), 색, 픽셀 번호."""
        if self.scene is None:
            raise SystemExit("먼저 사진을 찍으세요.")
        s = self.scene
        keep = (s["u"] % CLOUD_STEP == 0) & (s["v"] % CLOUD_STEP == 0) & (s["p"][:, 2] < tray_angle.TALL_MM) & (s["p"][:, 2] > -20) & self._inside(s["p"], s["area"])
        u, v = s["u"][keep], s["v"][keep]
        pack = lambda a, kind: base64.b64encode(np.ascontiguousarray(a, kind).tobytes()).decode()
        return {"ok": True, "xyz": pack(s["p"][keep], "<f4"), "rgb": pack(self.color[v, u][:, ::-1], "u1"), "uv": pack(np.stack([u, v], axis=1), "<u2")}

    # ---------- 촬영과 재기 ----------

    def _photo(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.app.real:
            return tray_angle.fake_shot(self.fake_name, [q[:3] for q in self.poses], self.app._camera()[0], t, FAKE_TABLE_Z, self.rng)
        if self.camera is not None:
            shot = self.camera[1](self.camera[0])
            if shot is not None:
                return np.array(shot[0]), np.array(shot[1])
            self._close_camera()  # 연결이 끊겼으면 아래의 예전 방식으로 새로 연결해 찍는다
        shots = [self.main_dir / "captures" / n for n in ("look_color.png", "look_depth.tiff")]
        why = self.app.run_all.run_stage(self.main_dir, ["look_shot.py"], shots)
        if why:
            raise SystemExit(why)
        color, depth = (cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_UNCHANGED) for f in shots)  # 한글 경로도 읽는다
        if color is None or depth is None:
            raise SystemExit("찍은 사진을 읽지 못했습니다.")
        return color, depth

    def _open_camera(self) -> None:
        """카메라를 한 번만 연결해 두고 계속 찍는다. 한 장마다 새 프로그램으로 연결했다 끊으면 몇 초씩 걸린다. 안 되면 예전 방식(look_shot.py)으로 찍는다."""
        if not self.app.real or self.camera is not None:
            return
        try:
            with contextlib.chdir(self.main_dir):
                code = runpy.run_path("../vision/1_capture_scene.py")
            ask, builtins.input = builtins.input, lambda _prompt="": "0"  # look_shot.py처럼 0번 카메라를 쓴다
            try:
                camera = code["Camera"]()
                if code["find_and_connect"](camera):
                    from mecheye.area_scan_3d_camera import Frame2D

                    def glance() -> np.ndarray | None:
                        frame = Frame2D()
                        return np.array(frame.get_color_image().data()) if camera.capture_2d(frame).is_ok() else None

                    self.camera = camera, code["capture"], glance
            finally:
                builtins.input = ask
        except Exception as e:  # noqa: BLE001 연결해 두지 못해도 정렬은 한다
            print(f"카메라를 열어 두지 못해 한 장씩 새로 연결합니다: {e}")

    def _close_camera(self) -> None:
        camera, self.camera = self.camera, None
        if camera is not None:
            camera[0].disconnect()

    def _result(self, reg: dict, part: dict, over: bool) -> dict:
        out = tray_angle.measure(reg, part) | {"over": over}
        if self.poses and "fake_off" in reg:  # 연습: 실제 방향을 알고 있다
            pose = min(self.poses, key=lambda q: math.dist(q[:2], part["mid"]))
            out["true"] = tray_angle.wrap(pose[2] + reg["fake_off"], reg["period"])
            out["err"] = None if out["deg"] is None else abs(tray_angle.wrap(out["deg"] - out["true"], reg["period"]))
        return out

    def _pick_area(self) -> list[list[float]]:
        """부품을 찾는 직사각형 [[x 최소, x 최대], [y 최소, y 최대]]. SEEN_AREA에서 놓을 칸 둘레를 빼고 남은 가장 큰 것이다. 잡을 자리를 정했으면 그 정사각형이다."""
        place = self._place()
        if place["pick_size"]:
            return self._pick_square(place)
        if taught(self.app):
            return [list(q) for q in self._seen()]
        area = self._cut_out(SEEN_AREA, [self._slot_xy(place, n) for n in range(place["count"])])
        return self._cut_out(area, [self._slot_xy(place, OTHER)]) if place["other"] else area

    def _tray(self) -> np.ndarray | None:
        """교시한 자세를 쓸 때 부품을 찾는 트레이의 네 모서리(사진 좌표). 가장자리를 조금 넓힌 것이다."""
        poses = taught(self.app)
        if poses is None:
            return None
        corner = np.array(poses["잡을 자세"]["tray"], float)
        out = corner - corner.mean(0)
        return corner + out / np.linalg.norm(out, axis=1)[:, None] * TRAY_EDGE_MM * math.sqrt(2)

    def _seen(self) -> tuple:
        """부품을 찾을 수 있는 직사각형 ((x 최소, x 최대), (y 최소, y 최대)). 교시한 자세면 비스듬한 트레이를 감싸는 것이다."""
        tray = self._tray()
        return SEEN_AREA if tray is None else tuple((float(low), float(high)) for low, high in zip(tray.min(0), tray.max(0)))

    def _pick_square(self, place: dict) -> list[list[float]]:
        """정한 잡을 자리에서 사진에 찍히는 부분."""
        half = place["pick_size"] / 2
        return [[max(low, at - half), min(high, at + half)] for at, (low, high) in zip((place["pick_x"], place["pick_y"]), self._seen())]

    @staticmethod
    def _cut_out(area, spots: list[tuple[float, float]]) -> list[list[float]]:
        """area에서 spots 둘레를 빼고 남은 가장 큰 직사각형."""
        (x0, x1), (y0, y1) = area
        xs, ys = zip(*spots)
        left, right, low, high = min(xs) - SLOT_CLEAR_MM, max(xs) + SLOT_CLEAR_MM, min(ys) - SLOT_CLEAR_MM, max(ys) + SLOT_CLEAR_MM
        rest = [((x0, min(x1, left)), (y0, y1)), ((max(x0, right), x1), (y0, y1)), ((x0, x1), (y0, min(y1, low))), ((x0, x1), (max(y0, high), y1))]
        rest = [q for q in rest if all(b - a >= PICK_MIN_MM for a, b in q)]
        # 여섯 칸처럼 칸을 빼면 자리가 남지 않을 때는 빼지 않는다. 부품이 칸과 너무 가까우면 _check_slots가 막는다
        return [list(q) for q in max(rest, key=lambda q: (q[0][1] - q[0][0]) * (q[1][1] - q[1][0]), default=area)]

    @staticmethod
    def _inside(p: np.ndarray, area: list[list[float]]) -> np.ndarray:
        (x0, x1), (y0, y1) = area
        return (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)

    def _draw(self) -> None:
        blank = [{"x_mm": q["mid"][0], "y_mm": q["mid"][1], "deg": None, "why": q["why"]} for q in self.scene["parts"]]
        path = self.app.image_path("tray")
        path.parent.mkdir(exist_ok=True)
        image = tray_angle.draw(self.color, self.scene, self.results or blank, self.picked)
        (x0, x1), (y0, y1) = self.scene["area"]
        edge = ((x0, y0), (x1, y0), (x1, y1), (x0, y1)) if self._place()["pick_size"] or self._tray() is None else self._tray()
        cv2.polylines(image, [np.array([tray_angle.to_pixel(self.scene, x, y, 0.0) for x, y in edge])], True, (0, 230, 255), 3, cv2.LINE_AA)
        cv2.imencode(".png", image)[1].tofile(path)

    @contextlib.contextmanager
    def _step(self, name: str, run: bool = True):
        """이 단계에 걸린 시간을 적는다. 중간에 멈춰도 그때까지의 시간이 남는다."""
        if run:
            self.running = name
        start, done = time.perf_counter(), False
        try:
            yield
            done = True
        finally:
            self.steps.append({"name": name if done else f"{name} (멈춤)", "s": time.perf_counter() - start, "run": run})

    def _set_rivals(self) -> None:
        """모양으로 등록한 부품이면 헷갈릴 수 있는 다른 부품들을 함께 넘긴다. 같은 부품을 이름만 다르게 또 등록한 것은 뺀다."""
        if self.reg is None or "shape" not in self.reg or "rivals" in self.reg:
            return
        others = shape_fit.ready()
        for f in (self.main_dir / "parts").glob("*.json") if self.app.real else ():
            with contextlib.suppress(SystemExit):
                others[f.stem] = tray_angle.load_feature(f)
        others.pop(self.name, None)
        self.reg["rivals"] = {n: q for n, q in others.items() if "shape" in q and not shape_fit.alike(self.reg, q)}

    def _is_other(self, scene: dict, part: dict, r: dict) -> bool:
        """등록한 부품이 아닌지. 인형처럼 커서 모양을 못 견준 것은 아는 부품들로 채워지는지 본다. 채워지면 부품끼리 붙은 것이라 그대로 둔다."""
        if tray_angle.is_other(self.reg, part, r):
            return True
        if r["deg"] is not None or not part["why"] or "shape" not in self.reg:
            return False
        points = scene["p"][scene["labels"][scene["v"], scene["u"]] == part["id"]]
        shapes = [q["shape"] for q in (self.reg, *self.reg.get("rivals", {}).values())]
        if max(cv2.minAreaRect(points[::5, :2].astype(np.float32))[1]) < BIG_MM or shape_fit.covered(points, shapes) > COVERED_MIN:
            return False
        r["why"] = "모르는 물건입니다(등록한 부품보다 크고 모양이 다릅니다)"
        return True

    def _measure_all(self) -> None:
        if self.gone:
            raise SystemExit("이미 옮긴 부품이 있는 사진입니다. 다시 찍으세요.")
        self.job = {}
        self.steps = [s for s in self.steps if s["name"] in ("촬영", "부품 찾기")]
        with self._step("각도 계산", run=False):
            self._set_rivals()
            self.results = [self._result(self.reg, part, False) for part in self.scene["parts"]] if self.reg else []
            if self.reg and "shape" in self.reg:  # 모양 전체로 봐서 다른 것이 확실하면 위에서 다시 찍지 않는다
                for part, r in zip(self.scene["parts"], self.results):
                    r["is_other"] = self._is_other(self.scene, part, r)
        self._log(self.results)
        self._draw()

    def shoot(self, body: dict) -> dict:
        why = self.app._wait_pose_problem()
        if why:
            return {"ok": False, "reason": why, "need_home": True}
        self.scene, self.picked, self.results, self.job, self.gone = None, None, [], {}, set()
        self.steps, self.after = [], False
        if not self.app.real:
            name = body.get("fake")
            if name not in tray_angle.FAKE_FACE:
                raise SystemExit("가상 부품을 고르세요.")
            if name != self.fake_name:
                self.reg, self.name = None, ""  # 다른 부품이면 특이점도 다시 고른다
            self.fake_name, self.poses = name, tray_angle.tray_poses(self.rng)
            if self._place()["count"] == 1:
                (x0, x1), (y0, y1) = self._pick_area()  # 여섯 개를 두면 사진 안에 놓을 자리가 남지 않는다
                self.poses = [((x0 + x1) / 2, (y0 + y1) / 2, self.poses[2][2])]
        self._open_camera()
        self._look_tray()
        return self.state()

    def _look_tray(self) -> None:
        """트레이를 찍어 부품을 찾고 잰다. 트레이에 부품이 없으면 지난 사진과 결과를 그대로 두고 SystemExit."""
        k, t = self.app._camera()
        with self._step("촬영", run=False):
            color, depth = self._photo(t)
        with self._step("부품 찾기", run=False):
            scene = tray_angle.find_parts(depth, k, t)
            area = self._pick_area()
            mine, tray = self._inside(np.array([q["mid"] for q in scene["parts"]]), area), self._tray()
            if tray is not None:
                mine &= np.array([cv2.pointPolygonTest(tray.astype(np.float32), tuple(map(float, q["mid"])), False) >= 0 for q in scene["parts"]])
                if abs(scene["table_z"] - FAKE_TABLE_Z) > TABLE_NEAR_MM:
                    raise SystemExit(f"사진에서 잰 작업대 높이가 {scene['table_z']:.0f} mm로 원래({FAKE_TABLE_Z:.0f} mm)와 다릅니다. 로봇이 잡을 자세에 있는지 확인하고 다시 찍으세요.")
            if not mine.any():
                raise tray_angle.NoPart("부품 놓는 영역 안에 부품이 없습니다. 그림의 노란 직사각형 안에 부품을 두고 다시 찍으세요.")
            # 영역 밖의 것은 재지도 옮기지도 않지만, 그리퍼가 부딪히지 않는지 볼 때는 그대로 둔다
            scene |= {"area": area, "away": [q for q, ok in zip(scene["parts"], mine) if not ok], "parts": [q for q, ok in zip(scene["parts"], mine) if ok]}
            self.color, self.scene, self.picked, self.job, self.gone, self.after = color, scene, None, {}, set(), False
        flat, self.scene["flat"] = tray_angle.from_above(self.color, k, t, self.scene["table_z"])
        path = self.app.image_path("tray_map")
        path.parent.mkdir(exist_ok=True)
        cv2.imencode(".png", flat)[1].tofile(path)
        self._measure_all()

    # ---------- 특이점 등록 ----------

    def pick(self, body: dict) -> dict:
        u, v = body.get("u"), body.get("v")
        if self.scene is None:
            raise SystemExit("먼저 사진을 찍으세요.")
        if self.gone:
            raise SystemExit("이미 옮긴 부품이 있는 사진입니다. 다시 찍으세요.")
        if any(isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a) for a in (u, v)):
            raise SystemExit("누른 자리를 읽지 못했습니다.")
        try:
            part, cell = tray_angle.pick(self.scene, u, v, 20 if body.get("edge") is True else 8)  # 선은 부품 바로 바깥을 눌러도 된다
            old = body.get("edge") is True or body.get("slope") is True or body.get("face") is True
            reg = self._whole(part, cell, body.get("period")) if not old else (tray_angle.register_edge if body.get("edge") is True else tray_angle.register_slope if body.get("slope") is True else tray_angle.register)(part, *cell)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        reg["top"] = part["top"]  # 다른 부품이 들어왔는지 볼 때 쓴다
        if self.poses:
            reg["fake_off"] = reg["dir"] - min(self.poses, key=lambda q: math.dist(q[:2], part["mid"]))[2]
        reg["photo"] = self._jpeg(tray_angle.snapshot(self.color, self.scene, part, reg))
        self.reg, self.name, self.picked = reg, "", (part, reg)
        self._measure_all()
        return self.state()

    @staticmethod
    def _jpeg(image: np.ndarray) -> str:
        return base64.b64encode(cv2.imencode(".jpg", image)[1].tobytes()).decode()

    @staticmethod
    def _whole(part: dict, cell: tuple[int, int], period) -> dict:
        """부품 모양 전체를 등록한다. 누른 자리는 앞이 어느 쪽인지만 알려 준다. 조금 빗나가도 되게, 누른 면의 방향을 잴 수 있으면 그것을 쓴다."""
        try:
            toward = tray_angle.register(part, *cell)["dir"]
        except ValueError:
            x, y = (v - tray_angle.HALF for v in cell)
            if math.hypot(x, y) * tray_angle.GRID < 4:
                raise ValueError("한가운데는 방향을 알 수 없습니다. 앞쪽(커넥터, 홈)을 누르세요.") from None
            toward = math.degrees(math.atan2(y, x))
        return shape_fit.register(part, toward, period if period in (90, 120, 180) else 360)

    def _file(self, body: dict):
        name = body.get("name")
        if not self.app.real:
            raise SystemExit("저장과 불러오기는 실제 장비 모드에서만 됩니다.")
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise SystemExit("이름은 한글, 영문, 숫자, _, -만 써서 30자 안으로 넣으세요.")
        return name, self.main_dir / "parts" / f"{name}.json"

    def save(self, body: dict) -> dict:
        name, path = self._file(body)
        if self.reg is None:
            raise SystemExit("먼저 사진에서 특이점을 누르세요.")
        if path.exists() and body.get("overwrite") is not True:
            return {"ok": False, "exists": True, "reason": f"{name}은 이미 있습니다."}
        self.reg["preset"] = self._place()["preset"]  # 이 부품을 다시 고르면 파지 번호도 함께 바뀐다
        tray_angle.save_feature(path, self.reg)
        self.name = name
        self.reg.pop("rivals", None)
        return self.state()

    def load(self, body: dict) -> dict:
        name, path = self._file(body)
        ready = shape_fit.ready()
        reg = tray_angle.load_feature(path) if path.exists() or name not in ready else ready[name]
        if "built_in" in reg:
            reg["photo"] = self._jpeg(shape_fit.picture(reg))
        if "preset" in reg:
            self._write_place(self._place() | {"preset": int(reg["preset"])})
        if not isinstance(reg.get("photo"), str) or not reg["photo"]:  # 사진을 함께 저장하기 전에 등록한 것
            reg |= {"photo": self._jpeg(tray_angle.height_picture(reg)), "photo_old": True}
        self.reg, self.name, self.picked = reg, name, None
        if self.gone:  # 지난 작업의 사진에는 이미 옮긴 부품이 있어 새 부품으로 잴 수 없다. 사진을 버리고 고르기만 한다. 시작하면 새로 찍는다
            self.scene, self.results, self.steps, self.job, self.gone, self.after = None, [], [], {}, set(), False
        if self.scene is not None:
            self._measure_all()
        return self.state()

    def parts(self, _body: dict) -> dict:
        """저장한 부품의 이름과 사진. 읽지 못하는 파일은 뺀다."""
        out = [{"name": n, "photo": self._jpeg(shape_fit.picture(q)), "goal": self._real_goal(q)} for n, q in shape_fit.ready().items() if not (self.main_dir / "parts" / f"{n}.json").exists()]
        for f in sorted((self.main_dir / "parts").glob("*.json")):
            with contextlib.suppress(SystemExit):
                reg = tray_angle.load_feature(f)
                out.append({"name": f.stem, "photo": reg.get("photo") or self._jpeg(tray_angle.height_picture(reg)), "goal": self._real_goal(reg)})
        return {"ok": True, "parts": out}

    def set_goal(self, body: dict) -> dict:
        """놓을 각도(화면의 각도기 눈금)를 바꾼다. 저장한 부품이면 파일에도 적는다."""
        deg = body.get("deg")
        if self.reg is None:
            raise SystemExit("먼저 부품을 고르세요.")
        if isinstance(deg, bool) or not isinstance(deg, (int, float)) or not -180 <= deg <= 180:
            raise SystemExit("목표 각도는 -180에서 180 사이 숫자로 넣으세요.")
        self.reg["goal"], self.job = float(tray_angle.wrap(deg - 90.0)), {}  # 눈금의 0°는 사진 오른쪽(-90°)이다. 0° 기준 보정은 쓸 때 뺀다(_real_goal)
        path = self.main_dir / "parts" / f"{self.name}.json"
        if "built_in" in self.reg and self.app.real:
            tray_angle.save_feature(path, self.reg)
        elif self.name and path.exists():
            path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | {"goal": self.reg["goal"]}, ensure_ascii=False), encoding="utf-8")
        return self.state()

    # ---------- 놓는 위치 ----------

    def _place(self) -> dict:
        path = self.main_dir / "tray_place.json"
        try:
            saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            place = self._checked_place({**PLACE, **saved})
            tray_angle.SHOW_DEG = 90.0 + place["base"]  # 로봇의 축이 컨베이어와 어긋난 만큼 눈금을 돌린다(12/31 실측 -7.8°)
            return place
        except (ValueError, TypeError):
            raise SystemExit("main/tray_place.json이 깨져 있습니다. 파일을 지우고 놓는 위치를 다시 저장하세요.") from None

    def _checked_place(self, given: dict) -> dict:
        out = {}
        for key, (low, high) in PLACE_RANGE.items():
            v = given.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high:
                raise SystemExit(f"{PLACE_LABEL[key]}는 {low}에서 {high} 사이 숫자로 넣으세요.")
            out[key] = float(v)
        if 0 < out["tip"] < TIP_MIN_MM:
            raise SystemExit(f"손끝 높이는 0(자동) 또는 {TIP_MIN_MM:.0f}에서 {PLACE_RANGE['tip'][1]} 사이 숫자로 넣으세요.")
        out["count"], out["preset"], out["other"] = int(out["count"]), int(out["preset"]), int(out["other"])
        return out

    def _write_place(self, place: dict) -> None:
        (self.main_dir / "tray_place.json").write_text(json.dumps(place, ensure_ascii=False, indent=2), encoding="utf-8")

    def set_place(self, body: dict) -> dict:
        place = self._checked_place({**self._place(), **body})
        self._check_apart(place)
        self._write_place(place)
        path = self.main_dir / "parts" / f"{self.name}.json"
        if self.app.real and self.name and self.reg and self.reg.get("preset") != place["preset"]:  # 고른 부품의 파지 번호로 기억한다
            self.reg["preset"] = place["preset"]
            tray_angle.save_feature(path, self.reg)
        self.job = {}
        return self.state() | {"far": self._far_slots(place)}

    def _check_apart(self, place: dict) -> None:
        """잡을 자리, 놓을 칸, 보관할 곳이 서로 떨어져 있는지. 걸리면 SystemExit."""
        named = [(f"놓을 칸 {n + 1}", self._slot_xy(place, n)) for n in range(place["count"])]
        other, step = self._slot_xy(place, OTHER), PLACE_RANGE["step"][0]
        if place["other"]:
            for name, at in named:
                if math.dist(at, other) < step:
                    raise SystemExit(f"보관할 곳이 {name}과 {step} mm보다 가깝습니다. 더 떨어뜨리세요.")
            named.append(("보관할 곳", other))
        if not place["pick_size"]:
            return
        area = self._pick_square(place)
        if any(b - a < PICK_MIN_MM for a, b in area):
            (x0, x1), (y0, y1) = self._seen()
            raise SystemExit(f"잡을 자리가 카메라에 {PICK_MIN_MM:.0f} mm도 안 보입니다. X {x0:.0f}~{x1:.0f}, Y {y0:.0f}~{y1:.0f} mm 안에 {PICK_MIN_MM:.0f} mm 넘게 들어오게 하세요.")
        for name, at in named:
            if math.dist(at, [min(max(v, a), b) for v, (a, b) in zip(at, area)]) < SLOT_CLEAR_MM:
                raise SystemExit(f"잡을 자리가 {name}과 {SLOT_CLEAR_MM:.0f} mm보다 가깝습니다. 떨어뜨리거나 한 변을 줄이세요.")

    def _far_slots(self, place: dict) -> list[str]:
        """어떤 손목 각도에서는 팔이 닿지 않는 칸의 이름. 실제로 옮길 때는 plan이 그 부품의 각도로 다시 본다."""
        mp = pick_engine._load_move_path(self.app.root)
        limits = self._load(mp)
        far = []
        for n in [*range(place["count"]), *([OTHER] if place["other"] else [])]:
            x, y = self._slot_xy(place, n)
            put_z = (self.scene["table_z"] if self.scene else FAKE_TABLE_Z) + TIP_MIN_MM + self._slot_dz(place, n) + SETTLE_MM
            poses = [mp.robot_io.Pose(x, y, z, (*limits.tool_rotation_deg[:2], float(rz))) for rz in range(-150, 151, 30) for z in (mp.SAFE_Z_MM, put_z)]
            if pick_engine.reach(self.app.root, self.app.real, limits, poses)[2]:
                far.append(self._slot_name(n))
        return far

    def here(self, _body: dict) -> dict:
        """지금 손가락 끝의 X, Y. 잡을 자리, 놓을 칸, 보관할 곳 위에 로봇을 세워 두고 자리를 읽을 때 쓴다. 로봇은 움직이지 않고 저장도 하지 않는다."""
        io = pick_engine.load_robot_io(self.app.root)
        limits = load_limits(self.app, io)
        now, joints = io.read_now(self.app.real, limits)
        w = self._tools()
        tip = io.to_tip(self._true_length(w, joints, now) if self.app.real else limits, now)
        x, y = self._to_photo(w, tip.x_mm, tip.y_mm, tip.rotation_deg[2])  # 옮길 때 넣는 보정을 미리 뺀다. 그래야 지금 자리로 돌아온다
        return {"ok": True, "x": round(x, 1), "y": round(y, 1)}

    def _used_path(self):
        return self.main_dir / "captures" / ("tray_used.json" if self.app.real else "tray_used_sample.json")

    def _used(self) -> list[int]:
        """부품을 놓은 칸(0부터). 보관할 곳은 사람이 비우는 것으로 보고 세지 않는다."""
        path = self._used_path()
        return [n for n in json.loads(path.read_text(encoding="utf-8")) if n != OTHER] if path.exists() else []

    def _set_used(self, used: list[int]) -> None:
        self._used_path().parent.mkdir(exist_ok=True)
        self._used_path().write_text(json.dumps(used), encoding="utf-8")

    def clear_slots(self, _body: dict) -> dict:
        self._set_used([])
        self.job = {}
        self.poses = [q for q in self.poses if len(q) == 3]
        return self.state()

    @staticmethod
    def _slot_xy(place: dict, n: int) -> tuple[float, float]:
        if n == OTHER:
            return place["other_x"], place["other_y"]
        return place["x"] + n // 3 * place["step"], place["y"] + n % 3 * place["step"]

    @staticmethod
    def _slot_dz(place: dict, n: int) -> float:
        return place["other_dz" if n == OTHER else "dz"]

    @staticmethod
    def _slot_name(n: int) -> str:
        return "보관할 곳" if n == OTHER else f"{n + 1}번 칸"

    # ---------- 집어서 돌려 놓는 경로 ----------

    def _load(self, move_path):
        """limits를 읽고, 교시한 자세면 옮기는 높이도 낮춘다."""
        if taught(self.app):
            move_path.SAFE_Z_MM = TRAVEL_Z_MM
        return load_limits(self.app, move_path.robot_io)

    def _tools(self) -> dict:
        root, robot_dir = self.app.root, self.app.root / "robot"
        move_path = pick_engine._load_move_path(root)
        limits = self._load(move_path)
        old_xy = limits.workspace_mm[:2]
        limits = dataclasses.replace(limits, workspace_mm=((-ARM_MM, ARM_MM), (-ARM_MM, ARM_MM), limits.workspace_mm[2]))
        settings = pick_engine.read_settings(root)
        with pick_engine.overrides(move_path, settings):
            wrist, jaw_off = move_path.WRIST_RZ_RANGE_DEG, move_path.JAW_OFFSET_FROM_TOOL_X_DEG
        fix = None if self.app.nooffset or not self.app.real else self._read_fix(robot_dir / "grip_fix.json")
        w = {
            "mp": move_path, "io": move_path.robot_io, "limits": limits, "wrist": wrist, "jaw_off": jaw_off, "gio": pick_engine._load_gripper_io(root), "checks": pick_engine._load_grasp_check(root),
            "fix": fix, "center": self._read_center() if fix else None, "saved_home": limits.home_pose, "offset": (None if self.app.nooffset or fix else pick_engine._read_offset(move_path, robot_dir, self.app.real)) or {"dx_mm": 0.0, "dy_mm": 0.0},
            "save_home": angle_check.load_save_home(robot_dir), "k": self.app._camera_file()[0], "place": self._place(), "taught": taught(self.app), "old_xy": old_xy,
        }
        if self.app.real:
            w["limits"] = self._true_length(w, limits.home_joints_deg, limits.home_pose)
        return w

    @staticmethod
    def _read_fix(path) -> dict | None:
        """grip_fix.json. 없으면 None(offset.json을 쓴다). 값이 이상하면 움직이기 전에 멈춘다."""
        if not path.exists():
            return None
        try:
            fix = json.loads(path.read_text(encoding="utf-8"))
            out = {"turn_deg": float(fix["turn_deg"]), "x": float(fix["x"]), "y": float(fix["y"]), "shift": [float(a) for a in fix["shift"]]}
            good = len(out["shift"]) == 2 and abs(out["turn_deg"]) <= 15 and math.hypot(out["x"], out["y"]) <= 100 and math.hypot(*out["shift"]) <= 15  # NaN도 여기서 걸린다
        except (ValueError, TypeError, KeyError):
            good = False
        if not good:
            raise SystemExit("robot/grip_fix.json의 보정값이 이상합니다. code/grip_fix.json을 다시 복사하세요. 로봇은 움직이지 않았습니다.")
        return out

    def _true_length(self, w: dict, joints, told):
        """로봇이 알려 준 자리(told)와 관절값으로 펜던트 TCP 길이를 알아내, 손가락 끝까지 FINGER_MM이 되게 맞춘 limits. 맞지 않으면 SafetyError."""
        view, pose_matrix = pick_engine._load_robot_view(self.app.root), w["save_home"].pose_matrix
        flange, now = view.link_frames(view.load_dh(), np.array(joints, float))[6], pose_matrix(told)
        x, y, tcp = flange[:3, :3].T @ (now[:3, 3] - flange[:3, 3])
        turned = math.degrees(np.linalg.norm(view.turn_vector(now[:3, :3] @ flange[:3, :3].T)))
        if math.hypot(x, y) > 3 or turned > 1 or not -1 < tcp < FINGER_MM:
            raise w["io"].SafetyError(f"관절값과 로봇이 알려 주는 자리가 맞지 않습니다(옆 {math.hypot(x, y):.0f} mm, 길이 {tcp:.0f} mm, 방향 {turned:.1f}°). 펜던트 TCP의 X, Y, 방향이 0인지 보세요.")
        return dataclasses.replace(w["limits"], tool_offset_mm=FINGER_MM - float(tcp), home_pose=told)

    @staticmethod
    def _fix_matrix(w: dict) -> np.ndarray:
        """로봇 좌표 → 사진 좌표 4×4. 보정이 없으면 그대로."""
        m, fix = np.eye(4), w["fix"]
        if fix:
            a = math.radians(fix["turn_deg"])
            m[:2, :2], m[:2, 3] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], (fix["x"], fix["y"])
        return m

    def _to_robot(self, w: dict, x: float, y: float, rz: float) -> tuple[float, float]:
        """사진 좌표 (x, y)에 그리퍼 가운데가 오게 하려면 로봇에 보낼 자리. rz는 로봇에 보낼 손목 각도."""
        if not w["fix"]:
            return x + w["offset"]["dx_mm"], y + w["offset"]["dy_mm"]
        at, a, (sx, sy) = np.linalg.inv(self._fix_matrix(w)) @ (x, y, 0, 1), math.radians(rz), w["fix"]["shift"]
        return float(at[0] - math.cos(a) * sx + math.sin(a) * sy), float(at[1] - math.sin(a) * sx - math.cos(a) * sy)

    def _to_photo(self, w: dict, x: float, y: float, rz: float) -> tuple[float, float]:
        """_to_robot의 반대."""
        if not w["fix"]:
            return x - w["offset"]["dx_mm"], y - w["offset"]["dy_mm"]
        a, (sx, sy) = math.radians(rz), w["fix"]["shift"]
        at = self._fix_matrix(w) @ (x + math.cos(a) * sx - math.sin(a) * sy, y + math.sin(a) * sx + math.cos(a) * sy, 0, 1)
        return float(at[0]), float(at[1])

    def _camera_at(self, w: dict, flange, joints) -> np.ndarray:
        """다른 자세에서 찍은 카메라 → 사진 좌표. 홈에서 잰 어긋남이 카메라가 달린 각도에서 온 것으로 보고 옮긴다. 홈에서는 T_base_cam과 같다."""
        t = angle_check.camera_pose(w["save_home"], flange, joints, w["limits"].home_pose, w["saved_home"])
        fix, home = self._fix_matrix(w), self.app._camera_file()[1]
        return fix @ t @ np.linalg.inv(home) @ np.linalg.inv(fix) @ home

    def _grip_h(self, w: dict, part: dict, other: bool = False, name: str | None = None) -> float:
        """작업대에서 손가락 끝까지의 높이. 화면에서 정한 값이고, 0이면 솟은 곳을 뺀 몸통 높이의 절반이다. 등록하지 않은 것(other)은 높이를 모르고 정한 값이라 늘 자동이다. 이 부품에 맞지 않는 값이면 ValueError."""
        grip_h, high = 0.0 if other else w["place"]["tip"], part["top" if "tilt" in self.reg and not other else "body"]  # 기울어진 면으로 등록한 부품은 평평한 윗면이 없다
        if not grip_h and name in GRIP_DEPTH:  # 실제로 맞춘 부품은 윗면에서 정한 깊이만 내려간다. 새로 등록한 부품은 아래에서 높이의 절반까지 내려간다
            grip_h = max(high - GRIP_DEPTH[name], TIP_MIN_MM)
        # 처음 보는 것은 솟은 곳까지 넣은 전체 높이의 절반에서 잡는다(PR #11). 몸통을 물 수 있는 만큼은 내려간다
        grip_h = grip_h or max(min(part["top"] / 2, high - HOLD_MIN_MM), TIP_MIN_MM)
        if high - TIP_MIN_MM < HOLD_MIN_MM:
            raise ValueError(f"부품 높이가 {high:.0f} mm로 낮아 집을 수 없습니다. {TIP_MIN_MM + HOLD_MIN_MM:.0f} mm는 되어야 합니다")
        if high - grip_h < HOLD_MIN_MM:
            raise ValueError(f"부품 높이가 {high:.0f} mm인데 손끝 높이가 {grip_h:.0f} mm라 물 곳이 모자랍니다. 손끝 높이를 {high - HOLD_MIN_MM:.0f} mm 이하로 낮추세요")
        w["checks"].checked_depth(part["top"] - grip_h, part["top"], w["gio"].JAW_LENGTH_MM, self.app.real)  # 솟은 곳까지 넣어 턱 길이를 본다
        return grip_h

    def _pick_path(self, w: dict, i: int, gone: set[int], slot: int) -> dict:
        """부품 i를 집어 slot 칸에 돌려 놓는 경로 6개. 보관할 곳이면 방향을 모르므로 돌리지 않는다. 할 수 없으면 ValueError."""
        if self.results[i].get("over"):  # 중심은 잡을 자세의 사진에서 맞춘 값이다
            w = w | {"center": None}
        limits, r, part, scene, other = w["limits"], self.results[i], self.scene["parts"][i], self.scene, slot == OTHER
        if other and part["top"] / 2 > part["body"] - HOLD_MIN_MM and not part.get("rim"):  # 컵처럼 속이 파이면 안쪽 바닥이 가장 넓은 면이다(12/31. 36 mm 육각 통을 15 mm로 봤다). 벽을 먼저 잡아 본다
            there = copy.copy(self)
            there.scene = scene | {"parts": [q if n != i else q | {"body": q["top"], "rim": True} for n, q in enumerate(scene["parts"])]}
            with contextlib.suppress(ValueError):
                return there._pick_path(w, i, gone, slot)
        grip_h = self._grip_h(w, part, other, r.get("seems") if other else self.name if "shape" in self.reg else None)
        past = [q[2] for q in self.tried if other and math.dist(q[:2], (r["x_mm"], r["y_mm"])) < SAME_PART_MM]
        if past:  # 한 번 놓친 것이다. 더 깊이, 다른 방향에서 잡는다
            grip_h = max(grip_h - DEEPER_MM, TIP_MIN_MM)
        deg, want = (0.0, 0.0) if other else (r["deg"], tray_angle.wrap(self._goal() - r["deg"]))
        # 손목 각도: 턱을 댈 수 있는 방향, 턱 3개 가운데 첫 턱으로 삼을 것, 구분되지 않는 방향 가운데 놓을 쪽을 모두 늘어놓는다
        g, label, mid = w["gio"], scene["labels"][scene["v"], scene["u"]], (r["x_mm"], r["y_mm"])
        (low, high), home_rz, period = w["wrist"], limits.tool_rotation_deg[2], 360.0 if other else self.reg["period"]
        lean = w["fix"]["turn_deg"] if w["fix"] else 0.0  # 사진 각도 - 로봇 각도
        own = scene["p"][label == part["id"]]
        hidden = part.get("above")  # 처음 사진에서 가려져 위에서 다시 찍은 점
        if hidden is not None:
            own = hidden
        if hidden is None and part.get("partial") and "shape" in self.reg and not other:
            own = shape_fit.model(self.reg, r["deg"], *mid)
        elif part.get("partial") and "hull" in self.reg and not other:  # 가려져 안 찍힌 쪽을 등록한 윗면 테두리로 채운다. 안 그러면 실제보다 가늘게 본다(12/31. 40 mm 모터를 36 mm로 봤다)
            hidden = np.r_[own, tray_angle.outline_points(self.reg, r["deg"], *mid, part["body"])]
            own = hidden
        ways = [(a, b) for jaw in grip_touch.jaw_choices(own, mid, part["body"], deg) for m in range(-6, 7) for n in range(-3, 4)
                if low <= (a := deg + jaw - w["jaw_off"] - lean + 120 * m) <= high and low <= (b := a + want + period * n) <= high and abs(b - a) <= TURN_MAX_DEG]
        if not ways:
            raise ValueError("손목이 돌 수 있는 범위 안에서 집고 놓을 방법이 없습니다")
        turns: dict[float, list] = {}  # 첫 턱 각도(사진 좌표)마다 (집을 때, 놓을 때) 손목 각도. 덜 도는 것부터. 120° 돌린 것은 같은 자리다
        for q in sorted(ways, key=lambda q: abs(q[0] - home_rz) + abs(q[1] - q[0])):
            turns.setdefault(round((q[0] + w["jaw_off"] + lean) % 120, 3), []).append(q)

        if past:
            turns = {a: q for a, q in turns.items() if all(abs((a - b + 60) % 120 - 60) > 20 for b in past)} or turns

        # 턱 자리와 닫히는 길. 이미 옮긴 부품은 없는 것으로 본다
        near = np.hypot(scene["p"][:, 0] - r["x_mm"], scene["p"][:, 1] - r["y_mm"]) < 100
        pts, label = scene["p"][near].T.copy(), label[near]
        pts[2][np.isin(label, [scene["parts"][n]["id"] for n in gone])] = 0.0
        small = ~np.isin(label, [q["id"] for q in scene["parts"] + scene["away"]]) & (np.hypot(pts[0] - r["x_mm"], pts[1] - r["y_mm"]) < 35)  # 몸통에 가려 떨어져 보이는 자기 조각과 가장자리
        bare = np.stack([q.ravel() for q in np.meshgrid(r["x_mm"] + np.arange(-80, 81, 2.0), r["y_mm"] + np.arange(-80, 81, 2.0))] + [np.zeros(81 * 81)])
        pts = np.c_[pts, bare]  # 사진 밖이나 그림자인 턱 자리는 빈 것으로 보고, 화면에서 사람이 눈으로 확인하게 한다(run의 clear_ok)
        mine = np.r_[(label == part["id"]) | small, np.zeros(bare.shape[1], bool)]
        if hidden is not None:
            pts, mine = np.c_[pts, hidden.T], np.r_[mine, np.ones(len(hidden), bool)]

        room = self._room_around(scene, part, gone, grip_h, g)
        need = 0.0

        def build(jaw0: float, c: grip_touch.Contact) -> dict:
            """이 자리로 집어 놓는 일. 턱이 다른 것에 걸리거나 옆 부품과 need mm보다 가깝거나 팔이 못 가면 ValueError."""
            if (gap := room(c.x, c.y, jaw0)) < need:
                raise ValueError(f"벌린 손가락이 옆 부품과 {max(gap, 0):.0f} mm까지 가까워집니다. {need:.0f} mm는 떨어져야 합니다")
            found = w["checks"].blocked_jaws(pts, mine, c.x, c.y, grip_h, jaw0, g.JAW_OPEN_DIAMETER_MM, g.JAW_THICK_MM, g.JAW_WIDTH_MM)
            found += w["checks"].blocked_paths(pts, mine, c.x, c.y, grip_h, jaw0, g.JAW_OPEN_DIAMETER_MM, g.JAW_WIDTH_MM, g.JAW_CLOSED_DIAMETER_MM)
            if found:
                raise ValueError(" / ".join(found))
            why = None
            for grip_rz, place_rz in turns[jaw0]:
                try:
                    path = self._grip_path(w, mid, (c.x, c.y), grip_h, grip_rz, place_rz, slot)
                except ValueError as e:
                    why = why or e
                    continue
                return {"i": i, "slot": slot, "jaw0": jaw0, "turn": place_rz - grip_rz, "path": path, "grip_h": grip_h, "wide": c.reach * 2, "aside": math.dist((c.x, c.y), mid), "depth": part["top" if "tilt" in self.reg and not other else "body"] - grip_h}
            raise why

        jaw = grip_touch.Jaw(g.JAW_WIDTH_MM, g.JAW_THICK_MM, g.JAW_CLOSED_DIAMETER_MM, g.JAW_OPEN_DIAMETER_MM)
        why = None
        for need in NEAR_GAPS_MM:  # 옆 부품과 넉넉히 떨어지는 손가락 방향부터 찾고, 없으면 조금씩 줄인다. 마지막 값보다 가까우면 집지 않는다. 옆 부품이 치워지면 다시 본다
            angles = [a for a in turns if room(*mid, a) >= need - 3]
            if not angles:
                why = why or ValueError(f"손가락을 어느 방향으로 돌려도 옆 부품과 {NEAR_GAPS_MM[-1]:.0f} mm보다 가깝습니다. 부품을 더 떨어뜨려 놓으세요")
                continue
            try:
                return grip_touch.search(own, mid, grip_h, angles, jaw, build)
            except ValueError as e:
                why = e
        raise why

    @staticmethod
    def _room_around(scene: dict, part: dict, gone: set[int], grip_h: float, g):
        """(집는 가운데 x, y, 첫 턱 각도)를 주면 벌린 세 손가락이 내려가고 오므리는 자리에서 옆 부품까지의 가장 짧은 거리(mm)를 내는 함수. 옆에 아무것도 없으면 inf."""
        label, near, discs = scene["labels"][scene["v"], scene["u"]], [], []
        for n, q in enumerate([*scene["parts"], *scene["away"]]):
            if q is part or n in gone or math.dist(q["mid"], part["mid"]) > 200:
                continue
            p = scene["p"][label == q["id"]]
            p = p[p[:, 2] > grip_h - 4, :2]  # 손끝보다 낮은 것은 스쳐도 닿지 않는다
            if len(p) < 20:
                continue
            near.append(p[:: max(1, len(p) // 3000)])
            if q.get("partial") or q["why"]:  # 가려져 덜 찍힌 부품은 안 보이는 쪽에도 있다고 본다
                discs.append((*q["mid"], max(25.0, float(np.percentile(np.hypot(*(p - q["mid"]).T), 95)))))

        inner, outer, half = g.JAW_CLOSED_DIAMETER_MM / 2, g.JAW_OPEN_DIAMETER_MM / 2 + g.JAW_THICK_MM, g.JAW_WIDTH_MM / 2

        def gap(x: float, y: float, jaw0: float) -> float:
            best = math.inf
            for deg in (jaw0, jaw0 + 120, jaw0 + 240):
                c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
                far = lambda dx, dy: np.hypot(np.maximum(np.maximum(dx * c + dy * s - outer, inner - dx * c - dy * s), 0), np.maximum(np.abs(dy * c - dx * s) - half, 0))
                for p in near:
                    d = far(p[:, 0] - x, p[:, 1] - y)
                    best = min(best, float(np.partition(d, 5)[5]))  # 튀는 점 몇 개는 건너뛴다
                for px, py, size in discs:
                    best = min(best, float(far(np.array(px - x), np.array(py - y))) - size)
            return best

        return gap

    def _speed_top(self) -> float:
        """고를 수 있는 가장 빠른 속도(mm/s). robot.json의 상한이다."""
        try:
            return float(json.loads((self.app.root / "robot" / "robot.json").read_text(encoding="utf-8"))["speed_max_mm_s"])
        except (OSError, ValueError, KeyError, TypeError):
            return 60.0

    def _pile_z(self, w: dict, floor: float, grip_h: float) -> float:
        """보관 통에 놓을 손끝 높이. 교시한 높이에서, 이번 작업에 넣은 것과 사진에 보이는 더미만큼 올린다. 더 올릴 수 없으면 ValueError."""
        z, top = w["taught"]["release_z"], w["mp"].SAFE_Z_MM - 5
        z = min(z + PILE_MM * min(self.dropped, PILE_MAX), top)
        (x, y), p, over = self._slot_xy(w["place"], OTHER), self.scene["p"], 10 + max(0.0, w["place"]["other_dz"])  # 통 자체는 더미로 보지 않는다
        pile = p[(np.hypot(p[:, 0] - x, p[:, 1] - y) < 70) & (p[:, 2] > over) & (p[:, 2] < tray_angle.TALL_MM), 2]
        if len(pile) > 200:
            z = max(z, floor + float(np.percentile(pile, 98)) + grip_h)
        if z > top:
            raise ValueError("보관 통에 물건이 너무 높이 쌓였습니다. 통을 비우세요")
        return z

    def _grip_path(self, w: dict, mid: tuple[float, float], grip: tuple[float, float], grip_h: float, grip_rz: float, place_rz: float, slot: int) -> list:
        """사진 좌표 grip에서 집어 부품 가운데(mid)가 slot 칸에 오게 놓는 경로 6개. 팔이 못 가면 ValueError."""
        mp, limits, place, scene, (gx, gy) = w["mp"], w["limits"], w["place"], self.scene, grip
        # 비켜 잡은 만큼 놓을 때도 비켜야 부품 가운데가 칸에 온다. 비킨 방향은 부품과 함께 돈다
        (slot_x, slot_y), turn = self._slot_xy(place, slot), math.radians(place_rz - grip_rz)
        dx, dy = gx - mid[0], gy - mid[1]
        put = slot_x + dx * math.cos(turn) - dy * math.sin(turn), slot_y + dx * math.sin(turn) + dy * math.cos(turn)
        sx, sy = self._to_robot(w, *put, place_rz)  # 칸도 사진에서 고른 자리라 집을 자리처럼 보정한다
        floor = TRAY_TOP_Z if w["taught"] else scene["table_z"]
        off = self._bent(w["center"], gx, gy) if w["center"] else (0.0, 0.0)
        (x, y), tip_z, put_z = self._to_robot(w, gx - off[0], gy - off[1], grip_rz), floor + grip_h, floor + grip_h + self._slot_dz(place, slot) + SETTLE_MM
        if slot == OTHER and w["taught"]:
            put_z = self._pile_z(w, floor, grip_h)
        rx, ry, _ = limits.tool_rotation_deg
        at = lambda px, py, z, rz: w["io"].Pose(px, py, z, (rx, ry, rz))
        path = [
            ("부품 위", at(x, y, mp.SAFE_Z_MM, grip_rz), mp.TRAVEL_MM_S), ("집는 높이", at(x, y, tip_z, grip_rz), mp.NEAR_MM_S), ("다시 부품 위", at(x, y, mp.SAFE_Z_MM, grip_rz), mp.TRAVEL_MM_S),
            ("놓을 칸 위", at(sx, sy, mp.SAFE_Z_MM, place_rz), mp.TRAVEL_MM_S), ("놓는 높이", at(sx, sy, put_z, place_rz), mp.NEAR_MM_S), ("다시 놓을 칸 위", at(sx, sy, mp.SAFE_Z_MM, place_rz), mp.TRAVEL_MM_S),
        ]
        path[3] = (*path[3][:2], pick_engine._turn_speed(path[3][2], path[2][1], path[3][1]))
        try:
            mp.check_path(path, limits)
        except w["io"].SafetyError as e:
            raise ValueError(str(e)) from None
        _, joints, why = pick_engine.reach(self.app.root, True, limits, [pose for _, pose, _ in path])
        why = why or self._line_problem(w, joints[2], path[2][1], path[3][1])
        if why:
            raise ValueError(why)
        return path

    def _line_problem(self, w: dict, joints, start, goal) -> str:
        """관절값 joints로 start에 있는 손끝이 goal까지 곧게 못 가면 이유 한 줄. 돌아와야 하므로 goal에서 촬영 대기 자세로 가는 길도 본다."""
        a, b = np.array([start.x_mm, start.y_mm]), np.array([goal.x_mm, goal.y_mm])
        near = a + (b - a) * min(max(float(-a @ (b - a)) / max(float((b - a) @ (b - a)), 1e-9), 0.0), 1.0)
        if np.hypot(*near) < COLUMN_MM - 0.1:
            return f"가는 길이 로봇 몸통에 너무 가깝습니다(가운데에서 {np.hypot(*near):.0f} mm, {COLUMN_MM:.0f} mm보다 멀어야 함)"
        view = pick_engine._load_robot_view(self.app.root)
        dh, joints = view.load_dh(), np.array(joints, float)
        to = view.link_frames(dh, joints)[6]
        to[:3, 3] += np.array([goal.x_mm - start.x_mm, goal.y_mm - start.y_mm, goal.z_mm - start.z_mm])
        steps, there = view.linear_steps(dh, joints, to)
        return self.home_problem(steps[-1]) if there else "그곳까지 곧게 가는 길 중간에 팔이 닿지 않거나 관절이 갑자기 많이 도는 곳이 있습니다"

    def home_problem(self, joints) -> str:
        """이 관절값에서 robot_io.move_home으로 가면 손끝이 몸통이나 작업대에 가까워지는지. 괜찮으면 빈 글."""
        view, limits = pick_engine._load_robot_view(self.app.root), load_limits(self.app, pick_engine.load_robot_io(self.app.root))
        dh, top = view.load_dh(), limits.workspace_mm[2][1]
        tip = lambda q: (lambda f: f[:3, 3] + f[:3, 2] * FINGER_MM)(view.link_frames(dh, q)[6])
        joints = np.array(joints, float)
        if (low := top - tip(joints)[2]) > 0:  # move_home은 먼저 곧게 올린다
            up = view.link_frames(dh, joints)[6]
            up[2, 3] += low
            joints = view.solve(dh, joints, up)
            if joints is None:
                return "촬영 대기 자세로 돌아가려고 위로 올릴 때 팔이 닿지 않는 곳입니다"
        way = np.array([tip(q) for q in np.linspace(joints, np.array(limits.home_joints_deg, float), 60)])
        if np.hypot(way[:, 0], way[:, 1]).min() < HOME_COLUMN_MM or way[:, 2].min() < HOME_LOW_Z_MM:
            return "촬영 대기 자세로 돌아가는 길에 그리퍼가 로봇 몸통이나 작업대에 가까워집니다. 그 자리는 쓸 수 없습니다"
        return ""

    def _next_pick(self, w: dict, gone: set[int], used: list[int], skip: dict[int, str]) -> dict | None:
        """잰 부품 가운데 지금 집을 수 있는 첫 번째. 없으면 None이고 이유가 skip에 남는다."""
        free = [n for n in range(w["place"]["count"]) if n not in used]
        for i, r in enumerate(self.results):
            if r["deg"] is None or i in gone:
                continue
            if not free:
                if w["place"]["count"] > 1:  # 한 개만 옮기는 시험에서는 나머지를 그냥 둔다
                    skip[i] = "놓을 칸이 없습니다"
                continue
            try:
                job = self._pick_path(w, i, gone, free[0])
                skip.pop(i, None)
                return job
            except ValueError as e:
                skip[i] = str(e)
        return None

    def _side_hidden(self, i: int, skip: dict[int, str]) -> bool:
        """각도는 쟀지만 옆면이 가려 잡을 자리를 못 찾은 부품인지. 위에서 다시 찍으면 찾을 수 있다. 이미 위에서 찍었으면 False다."""
        return i in skip and not self.results[i].get("over") and self.results[i]["deg"] is not None and (bool(self.scene["parts"][i].get("partial")) or "닿는 것이 없습니다" in skip[i])

    def _other_open(self, w: dict) -> bool:
        """등록한 부품이 아닌 것을 지금 보관할 곳에 놓을 수 있는지."""
        return bool(w["place"]["other"])

    def _check_slots(self, w: dict) -> None:
        """남은 칸이 부품과 겹치지 않고, 사진에 보이는 칸은 비었는지 본다. 걸리면 SystemExit."""
        p = self.scene["p"]
        if all(n in self._used() for n in range(w["place"]["count"])):
            raise SystemExit("놓을 칸이 모두 찼습니다. 부품을 치우고 「칸을 비웠음」을 누르세요. 로봇은 움직이지 않았습니다.")
        self._check_apart(w["place"])
        for n in range(w["place"]["count"]):
            if n in self._used():
                continue
            x, y = self._slot_xy(w["place"], n)
            if any(math.dist((x, y), q["mid"]) < PLACE_RANGE["step"][0] for q in self.scene["parts"] + self.scene["away"]):
                raise SystemExit(f"놓을 칸 {n + 1}(X {x:.0f}, Y {y:.0f})이 부품과 {PLACE_RANGE['step'][0]} mm보다 가깝습니다. 놓는 위치를 옮기세요.")
            if ((np.hypot(p[:, 0] - x, p[:, 1] - y) < 70) & (p[:, 2] > 10) & (p[:, 2] < tray_angle.TALL_MM)).sum() > 200:
                raise SystemExit(f"놓을 칸 {n + 1}(X {x:.0f}, Y {y:.0f})에 물건이 있습니다. 치우고 다시 찍으세요.")

    def _unseen(self, x: float, y: float) -> bool:
        """놓을 자리 둘레 45 mm에 깊이가 찍히지 않은 곳이 있는지. 그런 칸은 비었는지 사진으로 알 수 없다."""
        p = self.scene["p"]
        near = np.hypot(p[:, 0] - x, p[:, 1] - y) < 45
        seen = len(np.unique(np.floor((p[near, :2] - (x, y)) / 10), axis=0))
        full = np.stack(np.meshgrid(np.arange(-45, 45.5, 0.5), np.arange(-45, 45.5, 0.5)), axis=-1).reshape(-1, 2)
        return seen < 0.95 * len(np.unique(np.floor(full[np.hypot(*full.T) < 45] / 10), axis=0))

    def _ready(self) -> dict:
        if self.reg is None or not self.results:
            raise SystemExit("먼저 사진을 찍고 특이점을 고르세요. 로봇은 움직이지 않았습니다.")
        if self.gone:
            raise SystemExit("이미 옮긴 부품이 있는 사진입니다. 다시 찍으세요. 로봇은 움직이지 않았습니다.")
        if self._place()["pick_size"] and self.scene["area"] != self._pick_area():
            raise SystemExit("사진을 찍은 뒤 잡을 자리가 바뀌었습니다. 다시 찍으세요. 로봇은 움직이지 않았습니다.")
        limit = TOP_LIMIT_Z_MM - (40.0 - TRAVEL_Z_MM if taught(self.app) else 0.0) - self.scene["table_z"]
        if self.scene["tall_mm"] > limit:
            raise SystemExit(f"사진에 높이 {self.scene['tall_mm']:.0f} mm인 것이 있습니다. {limit:.0f} mm보다 높으면 그리퍼가 부딪힐 수 있어 움직이지 않습니다.")
        w = self._tools()
        self._check_slots(w)
        return w

    def plan(self, _body: dict) -> dict:
        w = self._ready()
        gone, used, skip, steps = set(), list(self._used()), {}, []
        while job := self._next_pick(w, gone, used, skip):
            steps.append(job)
            gone.add(job["i"])
            used.append(job["slot"])
        store = self._other_open(w)
        lost = [i for i, r in enumerate(self.results) if r["deg"] is None and (store or len(used) < w["place"]["count"]) or self._side_hidden(i, skip)]
        if not steps and not lost:
            raise SystemExit("옮길 수 있는 부품이 없습니다. " + " ".join(f"{i + 1}번: {why}." for i, why in skip.items()))
        lines = [f"{s['i'] + 1}번 → {'놓을 자리' if w['place']['count'] == 1 else self._slot_name(s['slot'])}, {abs(s['turn']):.0f}° 돌림, 집는 깊이 {s['depth']:.0f} mm(손끝은 작업대 위 {s['grip_h']:.0f} mm), 세 손가락은 지름 {s['wide']:.0f} mm에서 닿음(부품 가운데에서 {s['aside']:.0f} mm 비켜 잡음)" for s in steps] + [f"{i + 1}번: 수직 위에서 다시 찍고, 재어지면 옮김{', 등록한 부품이 아니면 돌리지 않고 보관할 곳(X ' + format(w['place']['other_x'], '.0f') + ', Y ' + format(w['place']['other_y'], '.0f') + ')에 놓음' if store else ''}" for i in lost] + [f"{i + 1}번은 지금 집을 수 없음: {why}" for i, why in skip.items() if i not in lost]
        lines += [f"주의: 놓을 자리({n + 1}번)는 사진에 다 보이지 않습니다. 비었는지 직접 보세요" for n in range(w["place"]["count"]) if n not in self._used() and self._unseen(*self._slot_xy(w["place"], n))]
        self.job = {"token": secrets.token_hex(4), "place": w["place"]}
        far = steps[0]["path"] if steps else []
        return self.state() | {"token": self.job["token"], "lines": lines, "first": [f"{name}  X {q.x_mm:.0f}, Y {q.y_mm:.0f}, Z {q.z_mm:.0f} mm" for name, q, _ in far]}

    # ---------- 수직 위에서 다시 찍기 ----------

    def _best_spot(self, w: dict, part: dict):
        """부품을 가장 바로 위에서 볼 수 있는 (손가락 끝 자세, 관절값). 없으면 None.

        카메라는 손목에 붙어 있어 손목 방향이 같으면 손끝과의 간격도 같다. 그래서 부품 바로 위에서 가까운 자리부터 늘어놓고, 팔이 닿는 첫 자리에서 멈춘다.
        모든 자리에 팔이 닿는지 먼저 보면 부품마다 십몇 초가 걸렸다(12/31)."""
        move_path, limits, place, (mx, my) = w["mp"], w["limits"], w["place"], map(float, part["mid"])
        (x0, x1), (y0, y1) = w["old_xy"]
        slots = [self._slot_xy(place, n) for n in [*range(place["count"]), *([OTHER] if place["other"] else [])]]
        if w["taught"]:  # 잡을 트레이도 예전 작업대 앞쪽 밖이다
            slots += [tuple(map(float, q["mid"])) for q in self.scene["parts"]]
        slots = [q for q in slots if w["taught"] or not (x0 <= q[0] <= x1 and y0 <= q[1] <= y1)]
        z, best, asked = self.scene["table_z"] + part["top"], None, {}
        # 카메라 보정은 관절값에 따라 달라서, 홈의 관절값으로 고르면 트레이에서는 사진에서 190픽셀까지 빗나갔다(12/31. 모터가 그리퍼 앞에 찍혀 못 쟀다).
        # 고른 자리의 관절값으로 다시 계산해 보고, 부품이 사진의 알맞은 곳에 들어올 때까지 되풀이한다
        for rz in (limits.tool_rotation_deg[2], *((0.0, 40.0) if w["taught"] else ())):  # 놓을 곳은 로봇이 많이 돌아간 자리라 손목도 따라 돌려야 카메라 보정 범위에 든다
            basis = limits.home_joints_deg
            for _ in range(4):
                near = move_path.robot_io.Pose(mx, my, move_path.SAFE_Z_MM, (*limits.tool_rotation_deg[:2], rz))
                try:
                    t = self._camera_at(w, move_path.robot_io.to_flange(limits, near), basis)
                except SystemExit:
                    break
                tries = []
                for dx in np.arange(-240, 241, SPOT_STEP_MM):
                    for dy in np.arange(-240, 241, SPOT_STEP_MM):
                        x, y = mx + float(dx), my + float(dy)
                        if math.hypot(x, y) < COLUMN_MM or not (x0 + 10 <= x < x1 - 10 and y0 + 10 <= y < y1 - 10 or any(abs(x - q[0]) <= 160 and abs(y - q[1]) <= 160 for q in slots)):
                            continue
                        at = self._camera_shift(w, t, x - mx, y - my)
                        if self._out_of_view(w, at, mx, my, z)[0] == 0:
                            tries.append((math.dist((mx, my), at[:2, 3]), len(tries), dataclasses.replace(near, x_mm=x, y_mm=y)))
                found = None
                for _, _, tip in sorted(tries):
                    key = (tip.x_mm, tip.y_mm, rz)
                    if key not in asked:
                        _, joints, why = pick_engine.reach(self.app.root, True, limits, [tip])
                        try:
                            asked[key] = None if why else (joints[0], self._camera_at(w, move_path.robot_io.to_flange(limits, tip), joints[0]))
                        except SystemExit:  # 6번 축이 카메라를 보정한 범위 밖인 자리
                            asked[key] = None
                    if asked[key]:
                        found = tip, *asked[key]
                        break
                if found is None:
                    break
                tip, basis, at = found
                off, side = self._out_of_view(w, at, mx, my, z)
                if best is None or (off, side) < best[0]:
                    best = (off, side), tip, basis
                if off == 0:
                    break
            if best is not None and best[0][0] == 0:
                break
        return None if best is None or best[0][0] > VIEW_SLACK_PX else best[1:]

    @staticmethod
    def _out_of_view(w: dict, t: np.ndarray, x: float, y: float, z: float) -> tuple[float, float]:
        """이 카메라 자리에서 찍으면 점 (x, y, z)이 알맞은 범위(VIEW_U, VIEW_V)를 몇 픽셀 벗어나는지와, 바로 위에서 얼마나 비켜 보는지(mm)."""
        c = (np.array([x, y, z]) - t[:3, 3]) @ t[:3, :3]
        u, v = c[0] / c[2] * w["k"]["fx"] + w["k"]["cx"], c[1] / c[2] * w["k"]["fy"] + w["k"]["cy"]
        return max(VIEW_U[0] - u, u - VIEW_U[1], VIEW_V[0] - v, v - VIEW_V[1], 0.0), math.dist((x, y), t[:2, 3])

    def _camera_shift(self, w: dict, t: np.ndarray, dx: float, dy: float) -> np.ndarray:
        """손끝을 로봇 좌표로 (dx, dy)만큼 옮겼을 때의 카메라 → 사진 좌표."""
        out = t.copy()
        out[:2, 3] += self._fix_matrix(w)[:2, :2] @ (dx, dy)
        return out

    # ---------- 혼자 이어서 하기 ----------

    def _glance(self) -> np.ndarray | None:
        """2D 사진을 작게 줄인 밝기. 3D보다 훨씬 빨라 움직임을 보는 데 쓴다. 못 찍으면 None."""
        color = self.camera[2]() if self.camera is not None else None
        if color is None:
            return None
        gray = color if color.ndim == 2 else cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(cv2.resize(gray, (320, 256), interpolation=cv2.INTER_AREA), (5, 5), 0).astype(np.float32)

    def _slot_full(self, w: dict, slot: int, t: np.ndarray) -> bool:
        """3D로 한 장 찍어, 놓은 자리에 물건이 있는지 본다. 잘 안 보이면 있다고 한다."""
        color, depth = self._photo(t)
        full, why = self._on_slot(w, slot, t, depth.astype(float))
        cv2.imencode(".png", color)[1].tofile(self.app.image_path("tray_slot"))  # 화면의 「놓는 자리」에 지금 모습을 보인다. 이력에는 놓은 직후 사진(tray_after)을 남긴다
        self.slot_seen = {"full": full, "n": (self.slot_seen or {"n": 0})["n"] + 1}
        if full:
            print(f"놓는 자리에 아직 있습니다: {why}")
        return full

    def _on_slot(self, w: dict, slot: int, t: np.ndarray, depth: np.ndarray) -> tuple[bool, str]:
        """놓은 자리 둘레에 물건이 있는지와 그렇게 본 이유. 손끝 높이 근처의 점은 벌린 그리퍼라 세지 않는다(12/31. 손가락을 부품으로 세어 빈 자리에서 계속 기다렸다)."""
        (x, y), k = self._slot_xy(w["place"], slot), w["k"]
        depth[~np.isfinite(depth) | (depth < tray_angle.NEAR_CAMERA_MM)] = np.nan
        v, u = np.mgrid[: depth.shape[0], : depth.shape[1]]
        p = np.stack([(u - k["cx"]) * depth / k["fx"], (v - k["cy"]) * depth / k["fy"], depth], axis=-1) @ t[:3, :3].T + t[:3, 3]
        high = p[..., 2] - self.scene["table_z"]
        near = (np.hypot(p[..., 0] - x, p[..., 1] - y) < CLEAR_MM) & (high < GRIPPER_LOW_MM)
        if near.sum() < 6000:
            return True, f"그 자리가 잘 안 보입니다(보인 픽셀 {near.sum()})"
        floor = float(np.clip(np.median(high[near]), -angle_check.TABLE_TOL_MM, angle_check.TABLE_TOL_MM))  # 카메라 자리에 따라 작업대가 몇 mm 높거나 낮게 나온다
        count = int((near & (high > floor + 10)).sum())
        return count > FULL_PX, f"바닥({floor:.1f} mm)보다 10 mm 넘게 높은 점 {count}개"

    def _wait_clear(self, w: dict, slot: int, t: np.ndarray, there: bool = True) -> bool:
        """놓은 부품을 치울 때까지 그 위에서 보며 기다린다. 2D 사진으로 치운 것과 손을 뺀 것을 보고, 3D 한 장으로 빈 것을 확인한 뒤 COUNT_S초를 센다. 「정지」를 누르면 False."""
        old = self._glance()
        if old is None:
            return self._wait_clear_3d(w, slot, t)
        moved = self._moved
        c = (np.array([*self._slot_xy(w["place"], slot), self.scene["table_z"] + 15]) - t[:3, 3]) @ t[:3, :3]
        u, v = (c[0] / c[2] * w["k"]["fx"] + w["k"]["cx"]) / 4, (c[1] / c[2] * w["k"]["fy"] + w["k"]["cy"]) / 4
        spot = np.hypot(np.arange(320)[None, :] - u, np.arange(256)[:, None] - v) < 25 * w["k"]["fx"] / c[2] / 4
        first, check, still, stirred, looked = old, not there, 0, False, time.monotonic()
        while not self.halt:
            now = self._glance()
            if now is None:
                return self._wait_clear_3d(w, slot, t)
            still, old = 0 if moved(now, old) else still + 1, now
            stirred |= not still  # 손이 들어왔다 나간 것이다
            # 회색 부품은 회색 종이와 밝기가 비슷해 2D로는 치운 것을 놓친다(12/31 모터). 움직임이 멎었거나 오래 지났으면 3D로 직접 본다
            check |= still >= STILL_LOOKS and (stirred and time.monotonic() - looked > 1.5 or time.monotonic() - looked > LOOK_AGAIN_S)
            gone = float((np.abs(now - first - np.median(now - first)) > 10)[spot].mean()) > 0.15
            self.running = self.hint + "놓은 부품을 치우면 혼자 이어서 합니다" if not (gone or check) else "손을 빼면 이어서 합니다"
            if still >= 2 and (gone or check):
                full, looked, stirred = self._slot_full(w, slot, t), time.monotonic(), False
                if full:  # 아직 있다. 지금 모습을 새 기준으로 삼는다
                    first, check, still = now, False, 0
                    continue
                before = self._glance()
                for left in range(COUNT_S, 0, -1):  # 세는 동안에도 손이 들어오는지 본다
                    self.running = f"{left}초 뒤에 움직입니다. 손을 넣지 마세요"
                    _beep()
                    until = time.monotonic() + 1.0
                    while time.monotonic() < until and before is not None:
                        seen = self._glance()
                        if seen is None or moved(seen, before):
                            before = None
                            break
                        time.sleep(0.05)
                    if before is None or self.halt:
                        break
                if self.halt:
                    return False
                if before is not None:
                    return True
                check, still = True, 0  # 무언가 움직였다. 처음부터 다시 본다
            time.sleep(0.05)
        return False

    def _wait_clear_3d(self, w: dict, slot: int, t: np.ndarray) -> bool:
        """놓은 부품을 치울 때까지 그 위에서 보며 기다린다. 치우고 손을 뺀 것을 본 뒤 COUNT_S초를 세고 True. 「정지」를 누르면 False. 로봇은 움직이지 않는다."""
        (x, y), last, still = self._slot_xy(w["place"], slot), None, 0
        k = w["k"]
        self.running = self.hint + "놓은 부품을 치우면 혼자 이어서 합니다"
        while not self.halt:
            depth = self._photo(t)[1].astype(float)
            depth[~np.isfinite(depth) | (depth < tray_angle.NEAR_CAMERA_MM)] = np.nan
            full = self._on_slot(w, slot, t, depth.copy())[0]
            quiet = last is not None and (np.abs(np.nan_to_num(depth) - last)[(last > 0) & np.isfinite(depth)] > 12).sum() < MOVED_PX
            last = np.nan_to_num(depth)
            still = 0 if full or not quiet else still + 1
            if still:
                self.running = f"{COUNT_S - still + 1}초 뒤에 움직입니다. 손을 넣지 마세요" if still <= COUNT_S else "이어서 합니다"
                _beep()
                if still > COUNT_S:
                    return True
                time.sleep(1.0)
            else:
                self.running = self.hint + "놓은 부품을 치우면 혼자 이어서 합니다" if full else "손을 빼면 이어서 합니다"
                time.sleep(CLEAR_LOOK_S)
            if not self.app.real:
                self.poses = [q for q in self.poses if len(q) == 3]  # 연습: 벨트가 가져간 것으로 본다
        return False

    def _next_round(self, w: dict) -> bool:
        """촬영 대기 자세에서 트레이를 다시 찍는다. 옮길 것이 있으면 True, 트레이가 비었으면 False."""
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        old, self.steps = self.steps, [{"name": "로봇과 그리퍼 연결 (이어서)", "s": 0.0, "run": True}]  # 이력은 이 단계가 있는 기록만 센다(history.py)
        before = self.results
        self.running = "트레이를 다시 찍는 중"
        try:
            self._look_tray()
        except tray_angle.NoPart:
            self.steps = old
            return False
        except SystemExit:
            self.steps = old
            raise
        new, self.steps = self.steps, old
        for r in [q for q in before if q.get("other")]:  # 보관할 곳에 넣었다고 본 것이 제자리에 남아 있으면 놓친 것이다
            if any(q["deg"] is None and math.dist((q["x_mm"], q["y_mm"]), (r["x_mm"], r["y_mm"])) < SAME_PART_MM for q in self.results):
                r |= {"other": False, "left": "집지 못해 다시 집습니다"}
                self.done["other"] -= 1
        self._log(before, "", stamp)
        self._log_times(stamp)
        self.steps = [{"name": "로봇과 그리퍼 연결 (이어서)", "s": 0.0, "run": True}, *new]
        limit = TOP_LIMIT_Z_MM - (40.0 - TRAVEL_Z_MM if w["taught"] else 0.0) - self.scene["table_z"]
        if self.scene["tall_mm"] > limit:
            raise SystemExit(f"사진에 높이 {self.scene['tall_mm']:.0f} mm인 것이 있어 멈췄습니다. {limit:.0f} mm보다 높으면 그리퍼가 부딪힐 수 있습니다.")
        self._check_slots(w)
        return True

    # ---------- 로봇 동작 ----------

    def run(self, body: dict) -> dict:
        """부르는 쪽(rotation_check_app.py)이 비상정지 확인을 먼저 받는다. 확인 번호는 한 번 쓰면 버린다."""
        if body.get("clear_ok") is not True:
            raise SystemExit("부품과 놓을 칸 둘레가 비었는지 확인하고 표시하세요. 로봇은 움직이지 않았습니다.")
        job, self.job = self.job, {}
        if not job or body.get("token") != job["token"]:
            raise SystemExit("확인 번호가 맞지 않습니다. 경로를 다시 만드세요. 로봇은 움직이지 않았습니다.")
        w = self._ready()
        if w["place"] != job["place"]:
            raise SystemExit("경로를 만든 뒤 놓는 위치가 바뀌었습니다. 경로를 다시 만드세요. 로봇은 움직이지 않았습니다.")
        io, limits, skip = w["io"], w["limits"], {}
        self.steps, self.halt = [s for s in self.steps if not s["run"]], False
        robot = gripper = None
        held, moved, reason, auto = False, False, "", body.get("auto") is True
        center, told = body.get("center") is True, ""
        if center and (self.name not in CENTER_PARTS or not w["taught"]):
            raise SystemExit(f"중심 맞추기는 잡을 자세를 저장한 뒤 둥근 부품({', '.join(CENTER_PARTS)})으로만 합니다. 로봇은 움직이지 않았습니다.")
        redo, speed = run_options(body, limits.speed_max_mm_s)
        limits = w["limits"] = dataclasses.replace(limits, speed_max_mm_s=float(speed))  # 홈으로 가기 전 올라가는 속도도 이 값을 쓴다
        near, turn = w["mp"].__dict__.setdefault("_first_speeds", (w["mp"].NEAR_MM_S, io.HOME_SPEED_DEG_S))  # 모듈은 한 번만 읽으므로 처음 값을 남겨 두고 거기서 줄인다
        w["mp"].TRAVEL_MM_S, w["mp"].NEAR_MM_S, io.HOME_SPEED_DEG_S = float(speed), min(near, speed * 2 / 3), turn * min(1.0, speed / 60.0)
        self.dropped = 0  # 이번 작업에서 보관 통에 넣은 개수
        self.tried = []  # 보관할 곳으로 옮기려고 집은 자리와 첫 턱 각도
        self.done, failed = {"put": 0, "other": 0}, []  # failed: 집지 못한 자리. 두 번 못 집으면 사람에게 맡긴다
        try:
            with self._step("카메라 연결"):
                self._open_camera()
            with self._step("로봇과 그리퍼 연결"):
                robot = io.connect(self.app.real, limits)
                with self._gripper_setting(w):
                    gripper = pick_engine.connect_gripper(self.app.real, limits, robot, self.app.root, self.name)
                io.require_home(robot, limits)
                if self.app.real:
                    limits = w["limits"] = self._true_length(w, robot.joints_deg(), robot.tool_pose())

            def go(pose, speed: float) -> str:
                """pose까지 곧게 간다. 길이 막히면 이유를 돌려주고 움직이지 않는다."""
                now = io.to_tip(limits, robot.tool_pose())
                joints = robot.joints_deg() if self.app.real else pick_engine.reach(self.app.root, True, limits, [now])[1][0]
                why = self._line_problem(w, joints, now, pose)
                if not why:
                    io.move_to(robot, limits, pose, speed)
                return why

            def go_or_home(pose, speed: float) -> None:
                """곧게 갈 수 없으면(놓을 곳이 로봇 옆이나 뒤일 때) 촬영 대기 자세를 거쳐 간다."""
                if why := go(pose, speed):
                    if not held:
                        io.move_home(robot, limits)
                        why = go(pose, speed)
                    if why:
                        raise io.SafetyError(f"{why}.")

            def switch(close: bool) -> None:
                nonlocal held
                last = close and self.app.real and gripper._grip in (w["gio"].GRIP_SIGNALS[5], w["gio"].GRIP_SIGNALS[OTHER_PRESET])
                if last and gripper._now != list(gripper._grip):
                    # 5번은 입력 2, 3인데 2가 먼저 켜진 순간은 「대기 2」라 안 닫힌 적이 있다(12/30). 뒤 입력부터 켜면 도중에도 모두 닫는 신호다. 8번(입력 1, 2, 4)도 그렇게 켠다
                    held = True
                    on = [n for n in (3, 2, 1, 0) if gripper._grip[n]]
                    gripper._send(tuple(int(n == on[0]) for n in range(4)))
                    for n in on[1:]:
                        robot.set_do(gripper._dos[n], 1)
                        gripper._now[n] = 1
                else:
                    (gripper.grip if close else gripper.release)()
                held = close
                if self.app.real:
                    time.sleep(OPEN_WAIT_S[0] if not close else OTHER_CLOSE_S if gripper._grip == w["gio"].GRIP_SIGNALS[OTHER_PRESET] else CLOSE_WAIT_S)
                    if not close:  # 열기 신호를 놓친 적이 있다(12/29). 한 번 더 껐다 켠다. 이미 열렸으면 움직이지 않는다
                        for n, on in enumerate(gripper._now):  # 켜 둔 것만 끈다. 신호 하나에 0.4초쯤 걸린다
                            if on != 0:
                                robot.set_do(gripper._dos[n], 0)
                                gripper._now[n] = 0
                        time.sleep(w["gio"].DO_OFF_HOLD_S)
                        gripper.release()
                        time.sleep(OPEN_WAIT_S[1])
                if not gripper.settled(w["gio"].GRIP_WAIT_S):
                    raise io.SafetyError("그리퍼가 여닫는 시간을 다 기다리지 못했습니다.")

            def look_placed(i: int, slot: int, up, measure: bool = True) -> np.ndarray | None:
                """놓고 곧게 올라온 자리(up)에서는 그리퍼가 부품을 가린다. 카메라가 부품 바로 위에 오게 옆으로 비켜 찍는다. 찍은 카메라 자리를 돌려준다. 못 찍었으면 None."""
                spot = self._best_spot(w, {"mid": self._slot_xy(w["place"], slot), "top": self.scene["parts"][i]["top"]})
                if spot is None:
                    return None  # 촬영 대기 자세에서 확인한다
                tip, joints = spot
                with self._step(f"{i + 1}번: 카메라를 놓은 부품 바로 위로 이동"):
                    if go(tip, pick_engine._turn_speed(w["mp"].TRAVEL_MM_S, up, tip)):
                        return None  # 촬영 대기 자세에서 확인한다
                    flange = pick_engine._settled_pose(robot, io.to_flange(limits, tip))
                if flange is None:
                    raise io.SafetyError("로봇이 보고한 자세가 찍을 자리와 다릅니다.")
                t = self._camera_at(w, flange, robot.joints_deg() if self.app.real else joints)
                self.hint = ""
                if measure:
                    self._check_placed(w, [self.results[i]], t, True)
                return t

            def hold_as(i: int, slot: int, known: bool) -> None:
                """이번에 집을 것에 맞는 파지 번호. 보관할 곳에 넣을 것은 오늘 부품과 크기가 다르다."""
                if self.app.real:
                    seems = shape_fit.ready().get(self.results[i].get("seems") or "", {})
                    gripper._grip = w["gio"].GRIP_SIGNALS[seems.get("preset", OTHER_PRESET) if slot == OTHER and not known else w["place"]["preset"]]

            def left_empty(i: int, slot: int, after) -> bool:
                """방향 불량을 들어 올린 채 옆으로 비켜 놓은 자리를 한 장 찍는다. 비었으면 True이고, 버린 뒤 이 자리로 돌아오지 않아도 된다. after는 다음에 갈 자리."""
                spot = self._best_spot(w, {"mid": self._slot_xy(w["place"], slot), "top": self.scene["parts"][i]["top"]})
                if spot is None:
                    return False
                tip, joints = spot
                if self._line_problem(w, joints, tip, after):
                    return False
                with self._step(f"{i + 1}번: 놓은 자리가 비었는지 보기"):
                    if go(tip, pick_engine._turn_speed(w["mp"].TRAVEL_MM_S, io.to_tip(limits, robot.tool_pose()), tip)):
                        return False
                    flange = pick_engine._settled_pose(robot, io.to_flange(limits, tip))
                    if flange is None:
                        raise io.SafetyError("로봇이 보고한 자세가 찍을 자리와 다릅니다.")
                    return not self._slot_full(w, slot, self._camera_at(w, flange, robot.joints_deg() if self.app.real else joints))

            def move(step: dict, again: bool = False) -> None:
                """부품 하나를 집어 정한 칸(또는 보관할 곳)에 놓는다. again이면 이미 놓은 것을 그 자리에서 다시 맞추거나, 보관할 곳으로 뺀다."""
                nonlocal moved
                i, slot = step["i"], step["slot"]
                hold_as(i, slot, again)
                if slot == OTHER and not again:
                    self.tried.append((self.results[i]["x_mm"], self.results[i]["y_mm"], step["jaw0"]))
                for n in range(1, len(step["path"]) + 1):
                    _, pose, speed = step["path"][n - 1]
                    moved = True
                    with self._step(f"{i + 1}번: {'보관할 곳 위로 이동' if slot == OTHER and n == 4 else STEP_NAMES[n - 1]}"):
                        if n == 4 and abs(pose.rotation_deg[2] - step["path"][2][1].rotation_deg[2]) > TURN_SPLIT_DEG:
                            before = step["path"][2][1]
                            half = io.Pose((before.x_mm + pose.x_mm) / 2, (before.y_mm + pose.y_mm) / 2, pose.z_mm, (*pose.rotation_deg[:2], (before.rotation_deg[2] + pose.rotation_deg[2]) / 2))
                            go_or_home(half, speed)
                        go_or_home(pose, speed)
                    if n == 3 and again and slot == OTHER:
                        step["empty"] = left_empty(i, step["from"], step["path"][3][1])
                        here = io.to_tip(limits, robot.tool_pose())  # 옆으로 비켜 있으니 여기서부터의 거리와 회전으로 속도를 다시 정한다
                        name, above, _ = step["path"][3]
                        step["path"][2:4] = [(step["path"][2][0], here, w["mp"].NEAR_MM_S), (name, above, pick_engine._turn_speed(w["mp"].TRAVEL_MM_S, here, above))]
                    if n == pick_engine.GRIP_AT:
                        self.gone.add(i)  # (again이면 이미 들어 있다) 여기서부터 제자리에 없다. 멈추면 다시 찍게 한다
                        with self._step(f"{i + 1}번: 그리퍼 닫기"):
                            switch(True)
                    elif n == pick_engine.RELEASE_AT:
                        if not again and slot != OTHER:
                            self._set_used([*self._used(), slot])  # 여는 도중 멈춰도 이 칸에 또 놓지 않게 먼저 적는다
                        with self._step(f"{i + 1}번: 그리퍼 열기"):
                            switch(False)
                        self.dropped += slot == OTHER
                        if again:
                            if slot == OTHER:
                                self.poses = [q for q in self.poses or [] if len(q) == 3 or math.dist(q[:2], self._slot_xy(w["place"], step["from"])) > SAME_PART_MM]
                            else:
                                self._fake_turn(slot, step["turn"], w["place"])
                            continue
                        self.results[i] |= {"other": True} if slot == OTHER else {"slot": slot + 1}
                        self.done["other" if slot == OTHER else "put"] += 1
                        self._fake_move(i, slot, step["turn"], w["place"])

            def carry() -> None:
                """지금 집을 수 있는 부품을 모두 옮긴다."""
                while not self.halt and (step := self._next_pick(w, self.gone, self._used(), skip)):
                    move(step)
                    t = look_placed(step["i"], step["slot"], step["path"][-1][1])
                    for turn in range(1, redo + 1):
                        if t is None or not (fix := self._fix_path(w, step)) or not self._calm_down(t):
                            break
                        off = self.results[step["i"]]["check"]["off"]
                        with self._step(f"{step['i'] + 1}번: 다시 맞추기 {turn}번째(오차 {off:+.1f}°)", False):
                            move(fix, True)
                        t = look_placed(step["i"], step["slot"], fix["path"][-1][1])
                        self.results[step["i"]].setdefault("check", {})["redo"] = turn
                    if t is not None and self._other_open(w) and (out := self._fix_path(w, step, OTHER)) and self._calm_down(t, "보관할 곳으로 뺍니다", "각도를 못 재서" if self.results[step["i"]]["check"]["deg"] is None else "방향이 틀어져"):
                        r = self.results[step["i"]]  # 정한 횟수만큼 다시 맞춰도 틀어졌거나, 놓은 각도를 못 쟀다
                        what = "각도를 못 재서" if r["check"]["deg"] is None else "방향 불량이라"
                        with self._step(f"{step['i'] + 1}번: {what} 보관할 곳으로 빼기", False):
                            move(out, True)
                        r["left"], r["reject"] = f"{what} 보관할 곳으로 뺐습니다", True
                        if out["empty"]:
                            self._set_used([n for n in self._used() if n != step["slot"]])
                            r["cleared"] = True
                            self._draw()
                            continue
                        if self.halt:
                            return  # 더 놓지 않으므로 자리를 확인하러 가지 않는다
                        t = look_placed(step["i"], step["slot"], step["path"][-1][1], False)  # 놓는 자리가 정말 비었는지는 아래 _wait_clear가 3D 한 장으로 본다
                    self._draw()
                    if not auto:
                        continue
                    r = self.results[step["i"]]
                    if (r.get("check") or {}).get("missed"):
                        failed.append((r["x_mm"], r["y_mm"]))
                        self.done["put"] -= 1
                    if t is None:
                        raise SystemExit("놓은 자리를 카메라로 볼 수 없어 혼자 이어서 하지 못합니다.")
                    if not self._wait_clear(w, step["slot"], t, (r.get("check") or {}).get("deg") is not None and not r.get("reject")):
                        return
                    self._set_used([n for n in self._used() if n != step["slot"]])
                    r["cleared"] = True

            def put_away(i: int) -> None:
                """등록한 부품이 아니거나 각도를 못 잰 것을 돌리지 않고 보관할 곳에 넣는다."""
                if self.halt or not self._other_open(w):
                    return
                try:
                    move(self._pick_path(w, i, self.gone, OTHER))
                except ValueError as e:
                    skip[i] = f"보관할 곳으로 빼려 했지만 집을 수 없습니다. {e}"

            def rest() -> None:
                """잰 부품을 모두 옮기고, 못 잰 것은 위에서 다시 찍어 옮긴다."""
                carry()
                for i, part in enumerate(self.scene["parts"]):
                    if i in self.gone or self.results[i].get("stuck"):
                        continue
                    if self.results[i]["deg"] is not None:
                        # 각도는 쟀지만 그리퍼에 가려 손가락이 닿을 옆면이 안 찍혔다. 위에서 다시 찍어 잡을 자리를 찾는다(12/31 고정자)
                        if not self._side_hidden(i, skip):
                            continue
                        part["again"] = True
                    if self.halt or len(self._used()) >= w["place"]["count"] and not self._other_open(w):
                        break
                    if self.results[i].get("is_other"):  # 처음 사진에서 이미 다른 것으로 보였다
                        put_away(i)
                        self._draw()
                        continue
                    spot = self._best_spot(w, part)
                    if spot is None:
                        self.results[i] |= {"why": self.results[i]["why"] + ". 카메라를 이 부품 위로 옮길 수 없습니다", "unsure": True}
                        put_away(i)
                        continue
                    tip, joints = spot
                    moved = True
                    with self._step(f"{i + 1}번: 카메라를 수직 위로 이동"):
                        go_or_home(tip, w["mp"].TRAVEL_MM_S)
                        flange = pick_engine._settled_pose(robot, io.to_flange(limits, tip))
                    if flange is None:
                        raise io.SafetyError("로봇이 보고한 자세가 찍을 자리와 다릅니다.")
                    t = self._camera_at(w, flange, robot.joints_deg() if self.app.real else joints)
                    with self._step(f"{i + 1}번: 수직 위에서 촬영과 각도 계산"):
                        self.results[i] = self._again(i, part, w["k"], t)
                    r = self.results[i]
                    r["unsure"] = r["deg"] is None and not r.get("is_other") and "is_other" in r  # 부품은 보이는데 위에서 찍어도 각도를 못 쟀다. 사진이 이상하거나 부품이 없어진 것은 아니다
                    if r.get("is_other") or r["unsure"]:
                        put_away(i)
                    self._draw()
                    carry()

            def centering() -> str:
                """부품마다 그 자리에서 한 번 잡았다 놓는다. 세 손가락이 부품을 그리퍼 가운데로 옮겨 놓으므로, 다시 찍으면 그리퍼가 사진의 어디로 갔는지 안다."""
                nonlocal moved
                went = []
                for i, r in enumerate(self.results):
                    if self.halt or r["deg"] is None:
                        continue
                    try:
                        path = self._pick_path(w, i, set(), 0)["path"]
                    except ValueError as e:
                        print(f"{i + 1}번은 건너뜁니다: {e}")
                        continue
                    for n, (_, pose, speed) in enumerate(path[:3], 1):
                        moved = True
                        with self._step(f"{i + 1}번 중심 맞추기: {STEP_NAMES[n - 1]}"):
                            go_or_home(pose, speed)
                        if n == pick_engine.GRIP_AT:
                            self.gone.add(i)
                            with self._step(f"{i + 1}번 중심 맞추기: 잡았다 놓기"):
                                switch(True)
                                switch(False)
                    at = path[1][1]
                    went.append((*self._to_photo(w, at.x_mm, at.y_mm, at.rotation_deg[2]), r["x_mm"], r["y_mm"]))
                with self._step("촬영 대기 자세로 복귀"):
                    io.move_home(robot, limits, xy_free=True)
                self._look_tray()
                return self._save_center(went)

            with self._step("그리퍼 벌리기"):
                switch(False)
            if center:
                told = centering()
            while not center:
                rest()
                with self._step("촬영 대기 자세로 복귀"):
                    io.move_home(robot, limits, xy_free=True)  # 마지막 자리는 놓을 칸 위일 수 있다. 방금 경로 검사를 통과한 자리다
                if not auto or self.halt or not any(q.get("slot") or q.get("other") for q in self.results):
                    break  # 이번 사진에서 하나도 못 옮겼으면 다시 찍어도 같다
                if not self._next_round(w):
                    break
                skip.clear()  # 번호가 새 사진의 것으로 바뀌었다
                for r in self.results:
                    if sum(math.dist((r["x_mm"], r["y_mm"]), q[:2]) < SAME_PART_MM for q in [*failed, *self.tried]) >= 2:
                        r |= {"deg": None, "why": "두 번 집지 못했습니다. 사람이 옮겨 주세요", "stuck": True}
            if left := [q for q in self.results if not center and not q.get("cleared") and (q.get("other") and not auto or q.get("slot") and (q.get("check") or {}).get("deg") is None)]:
                self._check_placed(w, left, self.app._camera()[1], False)  # 바로 위에서 못 잰 것만 한 번 더 찍는다
        except (io.SafetyError, SystemExit) as e:
            if held:
                todo = "부품을 잡은 채 멈췄습니다. 펜던트로 끝단을 작업대 가까이 내린 뒤 I/O 화면에서 그리퍼를 열어 부품을 치우고, 끝단을 올리세요."
            elif moved:
                todo = "펜던트로 끝단을 작업 범위 안에서 올린 뒤 「촬영 대기 자세로 보내기」를 누르세요."
            else:
                todo = "부품은 옮기지 않았습니다."
            reason = f"{e} {todo}"
        finally:
            self.running = ""
            if gripper is not None:
                gripper.disconnect()
            if robot is not None:
                robot.close()
            for i, why in skip.items():
                if i not in self.gone and i < len(self.results):
                    self.results[i] |= {"left": why}
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")  # 두 기록과 사진을 이 시각으로 잇는다(history.py)
            if not center:  # 중심 맞추기는 부품을 옮기지 않으므로 이력에 넣지 않는다
                self._log(self.results, reason, stamp)
                self._log_times(stamp)
                self.app.db.later(self.main_dir, w["place"]["tol"])
            self._draw()
            if self.app.real and not center:
                history.keep_photo(self.main_dir, stamp, self.app.image_path("tray_after" if self.after else "tray"))
        return self.state() | {"ok": not reason, "reason": reason, "need_home": bool(reason) and moved, "center": told}

    # ---------- 잡을 자세에서 집는 중심 맞추기 ----------

    def _save_center(self, went: list[tuple]) -> str:
        """went는 (보정 없이 계산한 그리퍼 자리 x, y, 잡기 전 부품 x, y). 방금 찍은 사진의 부품 자리와 견줘 tray_fix.json에 적는다. 화면에 보일 말을 돌려준다."""
        rows = []
        for gx, gy, x, y in went:
            near = [r for r in self.results if r["deg"] is not None and math.dist((r["x_mm"], r["y_mm"]), (x, y)) < SAME_PART_MM]
            if near:
                r = min(near, key=lambda r: math.dist((r["x_mm"], r["y_mm"]), (x, y)))
                rows.append((gx, gy, r["x_mm"] - gx, r["y_mm"] - gy, math.dist((r["x_mm"], r["y_mm"]), (x, y))))
        if not rows:
            raise SystemExit("잡았다 놓은 부품을 다시 찾지 못해 중심을 맞추지 못했습니다. 전에 맞춘 값은 그대로입니다.")
        q = np.array(rows, float)
        mid, shift, bend = q[:, :2].mean(0), q[:, 2:4].mean(0), np.zeros(2)
        if len(q) >= 3:  # 칸마다 다르게 어긋나면 배율과 회전까지 맞춘다
            d, e = q[:, :2] - mid, q[:, 2:4] - shift
            bend = np.array([(d * e).sum(), (d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]).sum()]) / (d**2).sum()
        fix = {"at": mid.tolist(), "shift": shift.tolist(), "bend": bend.tolist(), "joints_deg": taught(self.app)["잡을 자세"]["joints_deg"], "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "rows": np.round(q, 2).tolist()}
        if not self._good_center(fix):
            raise SystemExit(f"어긋남이 X {shift[0]:.0f}, Y {shift[1]:.0f} mm로 너무 커서 저장하지 않았습니다. 부품이 제대로 잡혔는지 보세요.")
        left = [math.dist(self._bent(fix, *r[:2]), r[2:4]) for r in rows]
        (self.main_dir / "tray_fix.json").write_text(json.dumps(fix, ensure_ascii=False, indent=1), encoding="utf-8")
        return f"부품 {len(rows)}개로 맞췄습니다. 이번에 잡을 때 평균 {q[:, 4].mean():.1f} mm 밀렸습니다" + (f". 맞춘 뒤 남는 차이는 평균 {np.mean(left):.1f} mm로 계산됩니다" if len(rows) >= 3 else ". 부품을 3개 이상 놓고 하면 칸마다 다른 차이도 맞춥니다")

    @staticmethod
    def _good_center(fix: dict) -> bool:
        return math.hypot(*fix["shift"]) <= CENTER_MAX_MM and math.hypot(*fix["bend"]) <= 0.1

    @staticmethod
    def _bent(fix: dict, x: float, y: float) -> tuple[float, float]:
        """이 자리에서 그리퍼가 계산보다 얼마나 옆으로 가는지(mm)."""
        dx, dy, (s, a) = x - fix["at"][0], y - fix["at"][1], fix["bend"]
        return fix["shift"][0] + s * dx - a * dy, fix["shift"][1] + a * dx + s * dy

    def _read_center(self) -> dict | None:
        """tray_fix.json. 없거나, 맞춘 뒤 잡을 자세를 다시 저장했으면 None."""
        path, poses = self.main_dir / "tray_fix.json", taught(self.app)
        if poses is None or not path.exists():
            return None
        try:
            fix = json.loads(path.read_text(encoding="utf-8"))
            if self._good_center(fix) and np.abs(np.subtract(fix["joints_deg"], poses["잡을 자세"]["joints_deg"])).max() < 0.1:
                return fix
        except (ValueError, TypeError, KeyError):
            pass
        print("tray_fix.json을 쓰지 않습니다. 잡을 자세가 바뀌었거나 값이 이상합니다. 중심 맞추기를 다시 하세요.")
        return None

    @contextlib.contextmanager
    def _gripper_setting(self, w: dict):
        """연결하는 동안만 이 화면의 배선 순서와 파지 번호를 쓴다."""
        g, new = w["gio"], {"GRIPPER_DOS": GRIPPER_DOS, "GRIP_PRESET_BY_CLASS": {self.name: w["place"]["preset"]}}
        old = {k: getattr(g, k) for k in new}
        vars(g).update(new)
        try:
            yield
        finally:
            vars(g).update(old)

    def _check_placed(self, w: dict, placed: list[dict], t: np.ndarray, over: bool) -> None:
        """다시 찍어 놓인 부품마다 각도와 자리를 확인한다. t는 찍는 자리의 카메라 → 사진 좌표, over는 부품 바로 위에서 찍는지. 실패해도 이유만 남긴다."""
        where = "부품 바로 위" if over else "촬영 대기 자세"
        self.seen = None
        first = {id(r): r["check"] for r in placed if not over and not r.get("other") and (r.get("check") or {}).get("why")}
        try:
            with self._step(f"놓은 뒤 촬영({where})"):
                color, depth = self._photo(t)
                self.calm = depth
            with self._step("놓은 뒤 각도 확인"):
                scene = tray_angle.find_parts(depth, w["k"], t)
                if over and abs(scene["table_z"] - self.scene["table_z"]) > angle_check.TABLE_TOL_MM:
                    raise ValueError(f"작업대 높이가 처음 사진과 {scene['table_z'] - self.scene['table_z']:+.0f} mm 달라 카메라 자리를 믿을 수 없습니다")
                found = [tray_angle.measure(self.reg, q) for q in scene["parts"]]
                for r in placed:
                    if r.get("other"):  # 방향은 볼 필요가 없고, 집혀서 처음 자리에 없는지만 본다
                        stay = any(math.dist(q["mid"], (r["x_mm"], r["y_mm"])) < SAME_PART_MM for q in scene["parts"])
                        r["check"] = {"deg": None, "why": "집지 못했습니다. 부품이 처음 자리에 그대로 있습니다" if stay else "", "missed": stay}
                        continue
                    x, y = self._slot_xy(w["place"], r["slot"] - 1)
                    m = min(found, key=lambda q: math.dist((q["x_mm"], q["y_mm"]), (x, y)))
                    dist = math.dist((m["x_mm"], m["y_mm"]), (x, y))
                    if dist > SAME_PART_MM:
                        stay = any(math.dist((q["x_mm"], q["y_mm"]), (r["x_mm"], r["y_mm"])) < SAME_PART_MM for q in found)
                        r["check"] = {"deg": None, "why": "집지 못했습니다. 부품이 처음 자리에 그대로 있습니다" if stay else f"놓을 자리에서 {SAME_PART_MM:.0f} mm 안에 부품이 없습니다", "missed": stay}
                    elif m["deg"] is None:
                        r["check"] = {"deg": None, "why": m["why"], "there": True}
                        self.seen = (scene, scene["parts"][next(n for n, q in enumerate(found) if q is m)], m)
                    else:
                        r["check"] = {"deg": m["deg"], "off": float(tray_angle.wrap(m["deg"] - self._goal(), self.reg["period"])), "dist": dist, "why": "", "where": where}
                        self.seen = (scene, scene["parts"][next(n for n, q in enumerate(found) if q is m)], m)
                cv2.imencode(".png", tray_angle.draw(color, scene, found))[1].tofile(self.app.image_path("tray_after"))
                self.after, self.slot_seen = True, None
        except (SystemExit, OSError, ValueError, cv2.error) as e:
            for r in placed:
                gone = r.get("other") and isinstance(e, tray_angle.NoPart)  # 하나뿐이던 것을 사진 밖 보관할 곳으로 옮겼다
                r["check"] = {"deg": None, "why": "" if gone else str(e)}
        for r in placed:  # 대기 자세에서는 놓을 곳이 안 보일 수 있다. 집지 못한 것이 아니면 바로 위에서 못 잰 이유를 남긴다
            if id(r) in first and r["check"]["deg"] is None and not r["check"].get("missed"):
                r["check"] = first[id(r)]

    def _fix_path(self, w: dict, step: dict, to: int | None = None) -> dict | None:
        """방금 놓은 부품이 허용 오차보다 틀어졌으면 그 자리에서 다시 집어 목표 각도로 놓는 경로. to가 OTHER면 보관할 곳으로 빼는 경로. 맞게 놓였거나 다시 집을 수 없으면 None."""
        c = self.results[step["i"]].get("check") or {}
        if self.halt or step["slot"] == OTHER or self.seen is None or (to is None or not c.get("there") if c.get("deg") is None else abs(c["off"]) <= w["place"]["tol"]):
            return None
        there = copy.copy(self)  # 화면이 읽는 사진과 결과는 그대로 두고, 놓은 자리 사진으로 경로를 짠다
        scene, part, m = self.seen
        there.scene, there.results = scene | {"away": [], "parts": [part, *(q for q in scene["parts"] if q is not part)]}, [m | {"seems": self.name}]
        slot = step["slot"] if to is None else to
        try:
            fix = there._pick_path(w | {"center": None}, 0, set(), slot)
            z = step["path"][4][1].z_mm  # 놓을 때의 손끝 높이 그대로 다시 집고 놓는다
            fix["path"] = [(name, w["io"].Pose(p.x_mm, p.y_mm, z, p.rotation_deg) if n == 1 or n == 4 and to is None else p, v) for n, (name, p, v) in enumerate(fix["path"])]
            w["mp"].check_path(fix["path"], w["limits"])
        except (ValueError, w["io"].SafetyError) as e:
            print(f"다시 맞출 수 없습니다: {e}")
            return None
        return fix | {"i": step["i"], "slot": slot, "from": step["slot"]}

    def _calm_down(self, t: np.ndarray, what: str = "다시 맞춥니다", because: str = "방향이 틀어져") -> bool:
        """다시 집기 전에 알리고, 이어서 찍은 2D 사진이 COUNT_S초 동안 그대로면 3D로 한 장 더 찍어 놓은 직후와 높이가 같은지 본다. 같을 때만 True.
        2D 사진을 놓은 직후 것과 견주면 조명이나 노출만 바뀌어도 손이 있다고 본다(12/31). 높이는 빛에 흔들리지 않고, 멈춰 있는 손이나 옮겨 놓은 부품도 알아챈다."""
        self.hint, start, still, old, seen = "", time.monotonic(), None, self._glance(), ""
        while not self.halt:
            now, glance = time.monotonic(), self._glance()
            if now - start > CALM_WAIT_S:
                print(f"{CALM_WAIT_S}초 동안 기다렸지만 집지 않았습니다({what}). {seen}")
                self.hint = "움직임이 보여 로봇이 집지 못했습니다. "
                return False
            if old is not None and glance is not None and self._moved(glance, old):
                still, seen = None, "사진이 계속 바뀌었습니다"
                self.running = f"움직임이 보여 기다립니다. 손을 빼면 {what}"
            else:
                if still is None:
                    still, beeps = now, 0
                if now - still >= COUNT_S:
                    changed = self._height_changed(self._photo(t)[1])
                    first, _, glance = self._glance(), time.sleep(0.15), self._glance()  # 3D를 찍으면 밝기가 바뀔 수 있어, 찍은 뒤의 두 장끼리 견준다
                    calm = first is None or glance is None or not self._moved(first, glance)
                    if changed <= CHANGED_PX and calm:
                        return True
                    still, seen = None, f"놓은 직후와 높이가 다른 곳이 {changed}픽셀입니다(기준 {CHANGED_PX})"
                    self.running = f"놓은 자리에 다른 것이 보여 기다립니다. 손을 빼면 {what}"
                else:
                    if int(now - still) >= beeps:
                        beeps += 1
                        _beep()
                    self.running = f"{because} {COUNT_S - int(now - still)}초 뒤 {what}. 손을 넣지 마세요"
            old = glance
            time.sleep(0.05)
        return False

    def _height_changed(self, depth: np.ndarray) -> int:
        """놓은 직후의 3D 사진(self.calm)과 높이가 HAND_MM 넘게 다른 픽셀 수. 가장자리에서 튀는 점은 뺀다."""
        a, b = np.nan_to_num(self.calm.astype(np.float32)), np.nan_to_num(depth.astype(np.float32))
        far = tray_angle.NEAR_CAMERA_MM
        off = ((a > far) & (b > far) & (np.abs(a - b) > HAND_MM)).astype(np.uint8)
        return int(cv2.morphologyEx(off, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)).sum())

    @staticmethod
    def _moved(a: np.ndarray, b: np.ndarray) -> bool:
        return float((np.abs(a - b - np.median(a - b)) > 10).mean()) > 0.002

    def _fake_turn(self, slot: int, turn: float, place: dict) -> None:
        """연습: 놓은 가상 부품을 그 자리에서 돌린다."""
        xy = self._slot_xy(place, slot)
        for n, q in enumerate(self.poses or []):
            if len(q) == 4 and math.dist(q[:2], xy) < SAME_PART_MM:
                self.poses[n] = (*q[:2], q[2] + turn, q[3])

    def _fake_move(self, i: int, slot: int, turn: float, place: dict) -> None:
        """연습: 가상 부품을 놓은 칸으로 옮긴다. 놓인 각도를 실제 방향에서 계산해 오차를 낸다."""
        if not self.poses:
            return
        r = self.results[i]
        n = min((n for n, q in enumerate(self.poses) if len(q) == 3), key=lambda n: math.dist(self.poses[n][:2], (r["x_mm"], r["y_mm"])))
        deg = self.poses[n][2] + turn
        self.poses[n] = (*self._slot_xy(place, slot), deg, "놓음")
        if "fake_off" in self.reg and slot != OTHER:
            r["put_err"] = abs(tray_angle.wrap(deg + self.reg["fake_off"] - self._goal(), self.reg["period"]))

    def _again(self, i: int, part: dict, k: dict, t: np.ndarray) -> dict:
        """부품 위에서 찍어 다시 잰다. 실패해도 로봇이 다음 부품과 홈으로 가게 이유만 남긴다. 집을 자리는 보정값(offset.json)을 잰 처음 사진의 것을 쓴다."""
        spot = {n: self.results[i][n] for n in ("x_mm", "y_mm")}
        lost = {**spot, "deg": None, "score": None, "over": True}
        try:
            scene = tray_angle.find_parts(self._photo(t)[1], k, t)
            if abs(scene["table_z"] - self.scene["table_z"]) > angle_check.TABLE_TOL_MM:
                return lost | {"why": f"작업대 높이가 처음 사진과 {scene['table_z'] - self.scene['table_z']:+.0f} mm 달라 카메라 자리를 믿을 수 없습니다"}
            near = min(scene["parts"], key=lambda q: math.dist(q["mid"], part["mid"]))
            if math.dist(near["mid"], part["mid"]) > SAME_PART_MM:
                return lost | {"why": "다시 찍은 사진에서 부품을 찾지 못했습니다"}
            out = self._result(self.reg, near, True)
            out["is_other"] = self._is_other(scene, near, out)
            if out["deg"] is not None and math.dist((out["x_mm"], out["y_mm"]), (spot["x_mm"], spot["y_mm"])) > MOVED_MM:
                return lost | {"why": f"다시 찍은 자리가 처음과 {MOVED_MM:.0f} mm 넘게 다릅니다. 부품이 움직였는지 보세요"}
            if part.get("partial") or part.get("again"):  # 처음 사진에서는 가려져 자리와 높이도 틀리다(12/31. 40 mm 모터를 36 mm로 봤다). 위에서 다 보고 잰 것을 쓴다
                part.update(body=near["body"], top=near["top"], above=scene["p"][scene["labels"][scene["v"], scene["u"]] == near["id"]])
                return out
            return out | spot
        except (SystemExit, OSError, ValueError, cv2.error) as e:
            return lost | {"why": str(e)}

    def stop(self, _body: dict) -> dict:
        """옮기던 부품까지 하고 멈추게 한다. 비상정지가 아니다."""
        self.halt = bool(self.running)
        return {"ok": True}

    def _log(self, results: list[dict], stopped: str = "", stamp: str = "") -> None:
        if not self.app.real or not results:
            return
        num = lambda x, n: "" if x is None else round(x, n)
        deg = lambda x: "" if x is None else round(tray_angle.shown(x), 2)
        rows = []
        for n, r in enumerate(results, 1):
            c = r.get("check") or {}
            rows.append([self.name or "(저장 안 함)", n, num(r["x_mm"], 1), num(r["y_mm"], 1), deg(r["deg"]), num(r["score"], 3), "부품 위" if r["over"] else "촬영 대기 자세", "보관할 곳" if r.get("other") else r.get("slot", ""),
                         deg(self._goal()), deg(c.get("deg")), num(c.get("off"), 2), num(c.get("dist"), 1), r["why"] or r.get("left", "") or c.get("why", "") or stopped])
        self._append("tray_angles.csv", ["등록 이름", "번호", "x_mm", "y_mm", "특이점 각도_deg", "일치 점수", "찍은 자리", "놓은 칸", "놓을 각도_deg", "놓은 뒤 각도_deg", "각도 차이_deg", "위치 차이_mm", "이유"], rows, stamp)

    def _log_times(self, stamp: str) -> None:
        if self.app.real:
            self._append("tray_times.csv", ["순서", "단계", "걸린 시간_s"], [[n, s["name"], round(s["s"], 2)] for n, s in enumerate(self.steps, 1)], stamp)

    def _append(self, name: str, header: list[str], rows: list[list], stamp: str = "") -> None:
        path = self.main_dir / name
        fresh, now = not path.exists(), stamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with path.open("a", newline="", encoding="utf-8-sig" if fresh else "utf-8") as f:
            w = csv.writer(f)
            if fresh:
                w.writerow(["시각", *header])
            w.writerows([now, *row] for row in rows)
