"""자리 티칭 — 손목 카메라 화면을 보며 키보드로 로봇을 조금씩 옮긴다. 화면은 app/tray.html의 「카메라 화면 보며 키보드로 옮기기」다.

- **로봇이 움직인다.** open은 손끝이 작업 범위보다 높으면 옮길 높이까지 곧게 내린다. move는 한 번에 STEPS 가운데 하나만큼만 가고 멈춘다. 이어서 가는 명령은 없어, 화면이 끊겨도 그 한 걸음에서 멈춘다
- X, Y 범위는 정해 두지 않는다. 움직일 때마다 비상정지, 높이, 속도, 팔이 닿는지, 로봇 몸통에 가깝지 않은지, 촬영 대기 자세로 돌아갈 수 있는지를 먼저 본다. 손끝은 작업대 위 TIP_MIN_MM 아래로 내려가지 않는다. 작업대에 놓인 물건은 보지 않으므로 사람이 보고 있어야 한다
- 화면의 위쪽이 사진 좌표 X+, 왼쪽이 Y+다. 사진과 로봇의 어긋남(grip_fix.json)만큼 돌려서 보낸다
- 열려 있는 동안 카메라와 로봇을 붙잡는다. 화면이 IDLE_S 동안 묻지 않으면 스스로 놓는다. 이때 로봇은 그 자리에 서 있다
"""

import base64
import math
import threading
import time

import cv2
import numpy as np

import pick_engine
import tray_angle
import tray_run

STEPS = (1.0, 5.0, 10.0)  # 한 번에 갈 거리(mm)
SPEED_XY_MM_S, SPEED_Z_MM_S = 30.0, 15.0
IDLE_S = 60.0  # 뒤로 숨은 브라우저 탭은 1분에 한 번만 묻기도 한다
LEAN_MAX_DEG = 2.0  # 그리퍼가 이보다 기울면 손끝 아래가 그 자리가 아니다
SETTLED_MM, SETTLE_S = 0.5, 1.0  # 도착 신호 뒤 보고한 자리가 목표와 같아지기를 기다리는 기준과 시간
MOVED_MM = 1.0  # 보고한 자리가 마지막 목표와 이보다 다르면 펜던트로 옮긴 것이라 보고한 자리에서 다시 시작한다


class Jog:
    def __init__(self, app) -> None:
        self.app = app
        self.robot = None  # None이면 닫혀 있다
        self.w: dict = {}
        self.limits = self.goal = None
        self.seen = 0.0
        self.stop = threading.Event()
        self.worker: threading.Thread | None = None
        self.shot = {"seq": 0, "jpg": "", "h": None}
        self.camera_error = ""

    # ---------- 화면에 주는 값 ----------

    def state(self, _body: dict | None = None) -> dict:
        self.seen = time.monotonic()
        robot = self.robot
        if robot is None:
            return {"ok": True, "open": False}
        try:
            tip = self._tip(robot)
            x, y = self.app.tray._to_photo(self.w, tip.x_mm, tip.y_mm, tip.rotation_deg[2])
        except (self.w["io"].SafetyError, OSError) as e:
            return {"ok": True, "open": True, "error": f"로봇 자리를 읽지 못했습니다. {e}"}
        return {"ok": True, "open": True, "error": self.camera_error, "x": round(x, 1), "y": round(y, 1), "up": round(tip.z_mm - self._table_z(), 1), **self.shot}

    # ---------- 열기, 옮기기, 닫기 ----------

    def open(self, _body: dict) -> dict:
        """부르는 쪽(rotation_check_app.py)이 비상정지 확인을 먼저 받는다."""
        if self.robot is not None:
            raise SystemExit("이미 열려 있습니다. 다른 창에서 끝낸 뒤 다시 여세요.")
        tray = self.app.tray
        self.w = w = tray._tools()
        io = w["io"]
        robot = None
        try:
            robot = io.connect(self.app.real, w["limits"])
            if self.app.real and not robot.sees_safety():  # 비상정지를 볼 수 없고, 화면과 이동이 같은 연결을 함께 읽게 된다
                raise io.SafetyError("로봇의 상태 포트가 닫혀 있어 비상정지 상태를 볼 수 없습니다. 이 기능은 쓸 수 없습니다.")
            told = robot.tool_pose()
            self.limits = tray._true_length(w, robot.joints_deg(), told) if self.app.real else w["limits"]
            axis = [w["save_home"].pose_matrix(q)[:3, 2] for q in (told, io.Pose(0, 0, 0, self.limits.tool_rotation_deg))]
            lean = math.degrees(math.acos(min(1.0, float(axis[0] @ axis[1]))))
            if lean > LEAN_MAX_DEG:
                raise io.SafetyError(f"그리퍼가 {lean:.1f}° 기울어 있습니다. 「촬영 대기 자세로 보내기」로 바로 세운 뒤 다시 여세요.")
            self.goal = None
            tip = self._tip(robot)
            if tip.z_mm > w["mp"].SAFE_Z_MM:
                self._go(robot, io.Pose(tip.x_mm, tip.y_mm, w["mp"].SAFE_Z_MM, tip.rotation_deg), w["mp"].NEAR_MM_S)
        except (io.SafetyError, OSError) as e:
            if robot is not None:
                robot.close()
            raise SystemExit(f"{e}") from None
        except BaseException:
            if robot is not None:
                robot.close()
            raise
        self.shot, self.camera_error, self.seen = {"seq": 0, "jpg": "", "h": None}, "카메라에 연결하는 중입니다.", time.monotonic()
        self.stop = threading.Event()
        self.robot = robot
        self.worker = threading.Thread(target=self._watch, args=(self.stop,), daemon=True)
        self.worker.start()
        return self.state()

    def move(self, body: dict) -> dict:
        """화면 위쪽(X+), 왼쪽(Y+), 위로 한 걸음. dx, dy, dz 가운데 하나만 1이나 -1이다."""
        if self.robot is None:
            raise SystemExit("티칭이 끝나 있습니다. 다시 시작하세요. 로봇은 움직이지 않았습니다.")
        way, step = [body.get(n, 0) for n in ("dx", "dy", "dz")], body.get("step")
        if any(isinstance(v, bool) or v not in (-1, 0, 1) for v in way) or sum(map(abs, way)) != 1 or isinstance(step, bool) or step not in STEPS:
            raise SystemExit("움직일 방향이나 거리가 잘못됐습니다. 로봇은 움직이지 않았습니다.")
        io, tip = self.w["io"], self._tip(self.robot)
        turn = self.app.tray._fix_matrix(self.w)[:2, :2].T  # 사진 방향 → 로봇 방향
        dx, dy = turn @ way[:2] * step
        z = tip.z_mm + way[2] * step
        low, high = self._table_z() + tray_run.TIP_MIN_MM, self.w["mp"].SAFE_Z_MM
        if way[2]:
            z = min(max(z, low), high)
            if abs(z - tip.z_mm) < 0.05:
                raise SystemExit(f"더 {'올라' if way[2] > 0 else '내려'}갈 수 없습니다. 손끝은 작업대 위 {low - self._table_z():.0f}~{high - self._table_z():.0f} mm에서만 움직입니다.")
        try:
            self._go(self.robot, io.Pose(tip.x_mm + float(dx), tip.y_mm + float(dy), z, tip.rotation_deg), SPEED_Z_MM_S if way[2] else SPEED_XY_MM_S)
        except (io.SafetyError, OSError) as e:
            raise SystemExit(str(e)) from None
        return {"ok": True}

    def close(self, body: dict | None = None) -> dict:
        """카메라와 로봇을 놓는다. home이면 촬영 대기 자세로 보낸 뒤 놓는다."""
        robot, reason = self.robot, ""
        if robot is None:
            return {"ok": True}
        io = self.w["io"]
        try:
            if (body or {}).get("home") is True:
                if self.app.real and (why := self.app.tray.home_problem(robot.joints_deg())):
                    raise io.SafetyError(why)
                io.move_home(robot, self.limits)
        except (io.SafetyError, OSError) as e:
            reason = f"촬영 대기 자세로 가지 못했습니다. {e}"
        finally:
            self.robot = None
            self.stop.set()
            robot.close()
            if self.worker is not None and self.worker is not threading.current_thread():
                self.worker.join(10)  # 카메라를 놓은 뒤 답해야 바로 사진을 찍을 수 있다
        return {"ok": not reason, "reason": reason}

    # ---------- 로봇 ----------

    def _table_z(self) -> float:
        return self.app.tray.scene["table_z"] if self.app.tray.scene else tray_run.FAKE_TABLE_Z

    def _tip(self, robot):
        """지금 손끝 자리. 마지막 목표와 거의 같으면 목표를 쓴다(걸음마다 읽기 오차가 쌓이지 않게)."""
        now, goal = self.w["io"].to_tip(self.limits, robot.tool_pose()), self.goal
        return goal if goal is not None and self._apart(now, goal) <= MOVED_MM else now

    @staticmethod
    def _apart(a, b) -> float:
        return math.dist((a.x_mm, a.y_mm, a.z_mm), (b.x_mm, b.y_mm, b.z_mm))

    def _go(self, robot, tip, speed: float) -> None:
        io = self.w["io"]
        now = self._tip(robot)
        joints = robot.joints_deg() if self.app.real else pick_engine.reach(self.app.root, True, self.limits, [now])[1][0]
        why = self.app.tray._line_problem(self.w, joints, now, tip)
        if why:
            raise io.SafetyError(f"{why}. 로봇은 움직이지 않았습니다.")
        io.move_to(robot, self.limits, tip, min(speed, self.limits.speed_max_mm_s))
        end = time.monotonic() + SETTLE_S
        while self._apart(io.to_tip(self.limits, robot.tool_pose()), tip) > SETTLED_MM and time.monotonic() < end:
            time.sleep(0.05)
        self.goal = tip

    # ---------- 카메라 ----------

    def _watch(self, stop: threading.Event) -> None:
        """사진을 계속 찍어 둔다. 카메라가 끊기면 다시 연결하고, 화면이 묻지 않으면 닫는다."""
        while not stop.is_set():
            camera = None
            try:
                take = self._take_fake
                if self.app.real:
                    camera, take = self._connect_camera()
                while not stop.is_set():
                    if time.monotonic() - self.seen > IDLE_S and self.app.lock.acquire(blocking=False):
                        try:
                            self.close()
                        finally:
                            self.app.lock.release()
                        return
                    self._keep(take())
                    self.camera_error = ""
                    stop.wait(0.05)
            except Exception as e:  # 화면이 멈추지 않게 이유를 보여 주고 다시 연결한다
                self.camera_error = f"카메라 화면이 없습니다. {e}"
                stop.wait(2)
            finally:
                if camera is not None:
                    camera.disconnect()

    @staticmethod
    def _connect_camera():
        from mecheye.area_scan_3d_camera import Camera, Frame2D

        infos, camera = Camera.discover_cameras(), Camera()
        if not infos or not camera.connect(infos[0]).is_ok():
            raise RuntimeError("카메라에 연결하지 못했습니다. 다른 프로그램이 카메라를 쓰고 있으면 끄세요.")

        def take() -> np.ndarray:
            frame = Frame2D()
            if not camera.capture_2d(frame).is_ok():
                raise RuntimeError("사진을 찍지 못했습니다. 다시 연결합니다.")
            return frame.get_color_image().data()

        return camera, take

    def _take_fake(self) -> np.ndarray:
        tray = self.app.tray
        return tray_angle.fake_shot(tray.fake_name, [q[:3] for q in tray.poses], self.w["k"], self._camera_now(), tray_run.FAKE_TABLE_Z, tray.rng)[0]

    def _camera_now(self) -> np.ndarray:
        """지금 카메라 → 사진 좌표. 펜던트 TCP가 바뀌었어도 되게, 손끝 자리를 저장한 홈과 같은 기준의 플랜지로 바꿔 쓴다."""
        robot, w = self.robot, self.w
        tip = self._tip(robot)
        joints = robot.joints_deg() if self.app.real else pick_engine.reach(self.app.root, True, w["limits"], [tip])[1][0]
        return self.app.tray._camera_at(w, w["io"].to_flange(w["limits"], tip), joints)

    def _keep(self, color: np.ndarray) -> None:
        level = np.percentile(cv2.cvtColor(color[:700:4, ::4], cv2.COLOR_BGR2GRAY), 90)
        jpg = cv2.imencode(".jpg", cv2.convertScaleAbs(color, alpha=min(3.0, 225 / max(level, 1))), [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
        try:
            h = self.ground(self.w["k"], self._camera_now(), self._table_z()).tolist()
        except SystemExit:  # 6번 축이 카메라를 보정한 범위 밖이면 자리를 그릴 수 없다
            h = None
        self.shot = {"seq": self.shot["seq"] + 1, "jpg": base64.b64encode(jpg.tobytes()).decode(), "h": h}

    @staticmethod
    def ground(k: dict, t: np.ndarray, table_z: float) -> np.ndarray:
        """작업대 위 사진 좌표 (X, Y, 1) → 화면 픽셀 3×3."""
        r = t[:3, :3].T
        return np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]]) @ np.stack([r[:, 0], r[:, 1], r @ (np.array([0, 0, table_z]) - t[:3, 3])], axis=1)
