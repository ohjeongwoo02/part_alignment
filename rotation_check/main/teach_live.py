"""위치 설정 — 펜던트나 손으로 로봇을 옮기는 동안 손목 카메라 화면을 계속 보여 주고, 그때의 로봇 자세를 저장한다. 화면은 app/tray.html의 「설정」이다.

- 로봇은 움직이지 않는다. 상태 포트만 읽으므로 펜던트의 브리지 스크립트도 필요 없다
- 저장하는 곳: main/taught_poses.json(세 자세와 트레이 모서리)과 main/tray_place.json(놓을 자리, 보관할 곳의 X, Y). 그리퍼가 기울었으면 손끝 자리는 그대로 두고 수직으로 세운 자세를 저장한다
- 켜져 있는 동안 카메라를 붙잡으므로 사진 찍기와 정렬은 할 수 없다. 화면이 IDLE_S 동안 묻지 않으면 스스로 놓는다
"""

import base64
import json
import math
import threading
import time
from datetime import datetime

import cv2
import numpy as np

import pick_engine
import tray_angle
import tray_run

IDLE_S = 60.0  # 뒤로 숨은 브라우저 탭은 1분에 한 번만 묻기도 한다
LEAN_MAX_DEG = 2.0  # 그리퍼가 이보다 기울면 손끝 아래가 그 자리가 아니다
STAND_MAX_DEG = 15.0  # 저장할 때 이만큼까지는 수직으로 세워 준다. 더 기울었으면 다시 옮기게 한다
STILL_S, STILL_DEG = 0.7, 0.1  # 저장하기 전에 로봇이 멈춰 있는지 보는 시간과 관절 차이
FRESH_S = 3.0  # 이보다 오래된 자세는 저장하지 않는다
RIM_MM = 6.0  # 트레이 테두리 윗면의 높이. 모서리를 누른 픽셀을 이 높이의 자리로 바꾼다
SIDE_MM = (120.0, 320.0)  # 트레이 한 변으로 볼 수 있는 길이
POSES = {"pick": "잡을 자세", "put": "놓을 자세", "other": "보관할 자세"}


class Live:
    def __init__(self, app) -> None:
        self.app = app
        self.worker: threading.Thread | None = None  # None이면 꺼져 있다
        self.stop = threading.Event()
        self.seen = 0.0
        self.now: dict = {}
        self.last: dict = {}  # 마지막으로 읽은 로봇 자세 {at, told, joints, limits}와 카메라 자리 cam

    def state(self, _body: dict | None = None) -> dict:
        self.seen = time.monotonic()
        return {"ok": True, "open": self.worker is not None, **self.now}

    def open(self, _body: dict) -> dict:
        if self.worker is None:
            self.last = {}
            self.now, self.stop = {"seq": 0, "error": "카메라에 연결하는 중입니다."}, threading.Event()
            self.seen = time.monotonic()
            self.worker = threading.Thread(target=self._watch, args=(self.app.tray._tools(), self.stop), daemon=True)
            self.worker.start()
        return self.state()

    def close(self, _body: dict | None = None) -> dict:
        worker, self.worker = self.worker, None
        self.stop.set()
        if worker is not None:
            worker.join(10)  # 카메라를 놓은 뒤 답해야 바로 사진을 찍을 수 있다
        return {"ok": True}

    def _watch(self, w: dict, stop: threading.Event) -> None:
        """사진을 계속 찍는다. 카메라나 로봇이 끊기면 다시 연결한다."""
        while not stop.is_set():
            camera = robot = None
            try:
                self.app.tray._close_camera()  # 정렬이 열어 둔 카메라와 함께 쓸 수 없다
                camera, take = self._connect_camera() if self.app.real else (None, lambda: self._take_fake(w))
                limits = None
                while not stop.is_set():
                    if time.monotonic() - self.seen > IDLE_S:
                        self.worker = None
                        return
                    now = {"seq": self.now["seq"] + 1, "jpg": self._jpeg(take()), "error": ""}
                    try:  # 로봇을 못 읽어도 화면은 보여 준다
                        if robot is None:
                            robot = w["io"].FakeRobot(w["limits"])
                            if self.app.real:
                                robot = w["io"].RealRobot(w["limits"].ip, False)  # 상태만 읽는다. 이동 명령은 보낼 수 없다
                                robot.wait_ready()
                        told, joints = robot.tool_pose(), robot.joints_deg()
                        limits = limits or (self.app.tray._true_length(w, joints, told) if self.app.real else w["limits"])
                        now |= self._where(w, limits, told, joints)
                        self.last |= {"at": time.monotonic(), "told": told, "joints": joints, "limits": limits}
                    except (w["io"].SafetyError, OSError) as e:
                        now["error"] = f"로봇 자리를 읽지 못했습니다. {e}"
                        if robot is not None:
                            robot.close()
                        robot = None
                    self.now = now
                    stop.wait(0.05)
            except Exception as e:  # 화면이 멈추지 않게 이유를 보여 주고 다시 연결한다
                self.now = {"seq": self.now["seq"] + 1, "error": f"카메라 화면이 없습니다. {e}"}
                stop.wait(2)
            finally:
                if camera is not None:
                    camera.disconnect()
                if robot is not None:
                    robot.close()

    def _where(self, w: dict, limits, told, joints) -> dict:
        """손끝 자리(사진 좌표)와, 작업대 위 자리를 화면 픽셀로 바꾸는 3×3 h."""
        tray, io = self.app.tray, w["io"]
        table_z = tray.scene["table_z"] if tray.scene else tray_run.FAKE_TABLE_Z
        tip = io.to_tip(limits, told)
        x, y = tray._to_photo(w, tip.x_mm, tip.y_mm, tip.rotation_deg[2])
        down = [w["save_home"].pose_matrix(q)[:3, 2] for q in (tip, io.Pose(0, 0, 0, limits.tool_rotation_deg))]
        lean = math.degrees(math.acos(min(1.0, float(down[0] @ down[1]))))
        try:
            cam = tray._camera_at(w, io.to_flange(w["limits"], tip), joints)
            h = self.ground(w["k"], cam, table_z).tolist()
        except SystemExit:  # 6번 축이 카메라를 보정한 범위 밖이면 자리를 그릴 수 없다
            cam = h = None
        self.last["cam"] = cam
        why = f"그리퍼가 {lean:.1f}° 기울어 있어 십자가 조금 어긋납니다. 저장할 때 수직으로 세웁니다." if lean > LEAN_MAX_DEG else "" if h else "손목이 많이 돌아가 있어 십자를 그릴 수 없습니다. 좌표는 맞습니다."
        return {"x": round(x, 1), "y": round(y, 1), "up": round(tip.z_mm - table_z, 1), "h": h, "error": why, "lean": lean > LEAN_MAX_DEG}

    # ---------- 저장 ----------

    def _still(self) -> dict:
        """멈춰 있는 로봇의 지금 자세. 움직이는 중이거나 읽지 못했으면 SystemExit."""
        if not self.app.real:
            raise SystemExit("연습 모드에는 움직일 로봇이 없어 위치를 저장하지 않습니다.")
        first = dict(self.last)
        time.sleep(STILL_S)
        last = dict(self.last)
        if self.worker is None or "at" not in first or "at" not in last or time.monotonic() - last["at"] > FRESH_S:
            raise SystemExit("로봇 자세를 읽지 못했습니다. 「카메라 켜기」를 누르고 화면에 좌표가 나온 뒤 다시 누르세요.")
        if max(abs(a - b) for a, b in zip(first["joints"], last["joints"])) > STILL_DEG:
            raise SystemExit("로봇이 움직이고 있습니다. 멈춘 뒤 다시 누르세요.")
        return last

    def _file(self):
        return self.app.root / "main" / "taught_poses.json"

    def _write(self, name: str, values: dict) -> None:
        """한 자세만 바꿔 쓴다. 바꾸기 전 파일은 captures/taught_poses_prev.json에 남긴다."""
        path = self._file()
        old = path.read_text(encoding="utf-8") if path.exists() else "{}"
        data = json.loads(old)
        data[name] = data.get(name, {}) | values
        prev = path.parent / "captures" / "taught_poses_prev.json"
        prev.parent.mkdir(exist_ok=True)
        prev.write_text(old, encoding="utf-8")
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.app.tray.job = {}

    def save(self, body: dict) -> dict:
        """지금 로봇 자세를 잡을 자세(pick), 놓을 자리(put), 보관할 곳(other)으로 저장한다."""
        which = body.get("which")
        if which not in POSES:
            raise SystemExit("어느 위치인지 알 수 없습니다.")
        now, tray = self._still(), self.app.tray
        w = tray._tools()
        io, limits, told = w["io"], now["limits"], now["told"]
        tip, joints, lean = self.stand(w, limits, told, now["joints"])
        x, y = tray._to_photo(w, tip.x_mm, tip.y_mm, tip.rotation_deg[2])
        up = tip.z_mm - tray_run.FAKE_TABLE_Z
        record = {"time": datetime.now().isoformat(timespec="seconds"), "joints_deg": [round(float(j), 3) for j in joints], "photo_xy": [round(x, 1), round(y, 1)], "above_table_mm": round(up, 1),
                  "taught_joints_deg": [round(float(j), 3) for j in now["joints"]], "taught_tool_pose": [told.x_mm, told.y_mm, told.z_mm, *told.rotation_deg]}
        if which == "pick":
            if tip.z_mm < tray_run.TRAVEL_Z_MM:
                raise SystemExit(f"손끝이 작업대 위 {up:.0f} mm로 너무 낮습니다. {tray_run.TRAVEL_Z_MM - tray_run.FAKE_TABLE_Z:.0f} mm보다 높은 곳에서 저장하세요.")
            tray._camera_at(w, io.to_flange(w["limits"], tip), joints)  # 카메라를 보정한 손목 범위 밖이면 여기서 멈춘다
        else:
            if which == "other" and not tray_run.TIP_MIN_MM <= up <= -tray_run.FAKE_TABLE_Z + tray_run.TRAVEL_Z_MM:
                raise SystemExit(f"손끝이 작업대 위 {up:.0f} mm입니다. 보관할 곳은 {tray_run.TIP_MIN_MM:.0f}~{tray_run.TRAVEL_Z_MM - tray_run.FAKE_TABLE_Z:.0f} mm 높이에서 저장하세요.")
            x, y = round(x, 1), round(y, 1)
            tray.set_place({"x": x, "y": y, "count": 1} if which == "put" else {"other": 1, "other_x": x, "other_y": y})
            record |= {"release_above_table_mm": round(up, 1)} if which == "other" else {"count": 1}
        self._write(POSES[which], record)
        return tray.state() | {"x": round(x, 1), "y": round(y, 1), "up": round(up, 1), "lean": round(lean, 1)}

    def stand(self, w: dict, limits, told, joints):
        """손끝 자리와 손목 각도는 그대로 두고 그리퍼를 수직으로 세운 (손끝 자세, 관절값, 원래 기울기)."""
        io, view, matrix = w["io"], pick_engine._load_robot_view(self.app.root), w["save_home"].pose_matrix
        tip, dh = io.to_tip(limits, told), view.load_dh()
        up = io.Pose(tip.x_mm, tip.y_mm, tip.z_mm, (180.0, 0.0, tip.rotation_deg[2]))
        lean = math.degrees(math.acos(min(1.0, float(matrix(tip)[:3, 2] @ matrix(up)[:3, 2]))))
        if lean > STAND_MAX_DEG:
            raise SystemExit(f"그리퍼가 {lean:.0f}° 기울어 있습니다. {STAND_MAX_DEG:.0f}° 안으로 세운 뒤 다시 저장하세요.")
        # 모델과 로봇이 알려 준 자세의 작은 차이는 그대로 두고, 손끝을 중심으로 돌린 만큼만 옮긴다
        flange, at = view.link_frames(dh, np.array(joints, float))[6], np.eye(4)
        at[:3, :3] = matrix(up)[:3, :3] @ matrix(told)[:3, :3].T
        point = flange[:3, 3] + flange[:3, 2] * tray_run.FINGER_MM
        at[:3, 3] = point - at[:3, :3] @ point
        new = view.solve(dh, np.array(joints, float), at @ flange)
        if new is None:
            raise SystemExit("그리퍼를 수직으로 세우면 팔이 닿지 않는 자리입니다. 조금 옮긴 뒤 다시 저장하세요.")
        return up, new, lean

    def corners(self, body: dict) -> dict:
        """카메라 화면에서 누른 트레이의 네 모서리(픽셀)를 저장한다."""
        uv = body.get("uv")
        if not isinstance(uv, list) or len(uv) != 4 or not all(isinstance(q, list) and len(q) == 2 and all(isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(a) for a in q) for q in uv):
            raise SystemExit("트레이의 네 모서리를 하나씩 누르세요.")
        now, tray = self._still(), self.app.tray
        if now.get("cam") is None:
            raise SystemExit("손목이 많이 돌아가 있어 모서리의 자리를 알 수 없습니다. 「잡을 자세」에서 누르세요.")
        table_z = tray.scene["table_z"] if tray.scene else tray_run.FAKE_TABLE_Z
        at = np.linalg.solve(self.ground(tray._tools()["k"], now["cam"], table_z + RIM_MM), np.c_[np.array(uv, float), np.ones(4)].T).T
        at = at[:, :2] / at[:, 2:]
        turn = np.arctan2(*(at - at.mean(0)).T[::-1])
        at = at[np.argsort(turn)]
        side = np.linalg.norm(at - np.roll(at, 1, 0), axis=1)
        if side.min() < SIDE_MM[0] or side.max() > SIDE_MM[1] or side.max() / side.min() > 1.25:
            raise SystemExit(f"네 변이 {', '.join(f'{v:.0f}' for v in side)} mm로 나옵니다. 트레이의 바깥 모서리 네 곳을 다시 누르세요.")
        self._write(POSES["pick"], {"tray": at.round(1).tolist()})
        return tray.state() | {"sides": side.round(0).tolist()}

    # ---------- 카메라 ----------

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

    def _take_fake(self, w: dict) -> np.ndarray:
        tray = self.app.tray
        return tray_angle.fake_shot(tray.fake_name, [q[:3] for q in tray.poses], w["k"], self.app._camera()[1], tray_run.FAKE_TABLE_Z, tray.rng)[0]

    @staticmethod
    def _jpeg(color: np.ndarray) -> str:
        level = np.percentile(cv2.cvtColor(color[:700:4, ::4], cv2.COLOR_BGR2GRAY), 90)
        jpg = cv2.imencode(".jpg", cv2.convertScaleAbs(color, alpha=min(3.0, 225 / max(level, 1))), [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
        return base64.b64encode(jpg.tobytes()).decode()

    @staticmethod
    def ground(k: dict, t: np.ndarray, table_z: float) -> np.ndarray:
        """작업대 위 사진 좌표 (X, Y, 1) → 화면 픽셀 3×3."""
        r = t[:3, :3].T
        return np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]]) @ np.stack([r[:, 0], r[:, 1], r @ (np.array([0, 0, table_z]) - t[:3, 3])], axis=1)
