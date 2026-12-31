"""여러 부품 정렬 앱 — 등록한 특이점으로 각도를 재고, 등록할 때의 각도로 돌려 놓은 뒤 다시 찍어 확인한다.

실행: python rotation_check_app.py            연습 모드 (가상 부품, 연습 로봇, 연습 그리퍼)
      python rotation_check_app.py real       실제 장비 모드 (카메라, HCR-3A, 그리퍼)
      --port 8765                   다른 포트로 연다
      --no-browser                  브라우저를 자동으로 열지 않는다
- 이 컴퓨터(127.0.0.1)에서만 열린다. 화면은 app/ 폴더, API는 /api/ 아래다
- 로봇은 화면의 「시작」과 「촬영 대기 자세로 보내기」에서만 움직인다
- 한 번에 한 요청만 실행한다. 실행 중 다른 요청은 「실행 중」으로 거절한다
각도 계산은 tray_angle.py, 로봇 이동은 tray_run.py가 한다.
"""

import atexit
import importlib.util
import json
import os
import sys
import threading
import time
import traceback
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import ClassVar
from urllib.parse import urlparse

import numpy as np

import db_link
import history
import pick_engine
import teach_live
import tray_run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # rotation_check 폴더
APP_DIR = HERE / "app"
HOST = "127.0.0.1"
PORT = 8765
BODY_MAX = 64 * 1024
BUSY = "실행 중입니다. 지금 실행이 끝난 뒤 다시 누르세요."
NOT_CONFIRMED = "확인이 빠졌습니다. 비상정지 버튼 옆에 사람이 있는지 확인하고 다시 누르세요. 로봇은 움직이지 않았습니다."


class Reply(Exception):
    """요청을 여기서 끝내고 안내 한 줄로 답한다(로봇·파일은 그대로)."""

    def __init__(self, reason: str, status: int = 200) -> None:
        super().__init__(reason)
        self.reason, self.status = reason, status


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise Reply(f"{path.as_posix()}가 없습니다.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _confirmed(body: dict) -> None:
    if body.get("estop_ok") is not True or body.get("confirm") is not True:
        raise Reply(NOT_CONFIRMED)


# 로봇도 카메라도 쓰지 않는 요청. 연결을 확인하는 중에도 기다리지 않는다
NO_DEVICE = {"/api/tray/load", "/api/tray/save", "/api/tray/pick", "/api/tray/place", "/api/tray/goal", "/api/tray/clear", "/api/history/clear"}


class App:
    """요청을 처리하는 함수들. 실행 사이에 남는 상태는 tray_run.Tray가 갖는다."""

    def __init__(self, root: Path, real: bool, nooffset: bool = False) -> None:
        self.root, self.real, self.nooffset = Path(root), real, nooffset
        self.lock = threading.Lock()
        self.probe = threading.Lock()  # 연결을 확인하는 동안 잡는다
        self.links = {"ok": True, "robot": None, "camera": None, "note": ""}  # 마지막 연결 확인. None은 아직 모름, 빈 글은 연결됨, 그 밖은 안 되는 이유
        self.run_all = _load(self.root / "gripper" / "2_run_all.py", "_main_app_run_all")
        self.tray = tray_run.Tray(self)
        self.live = teach_live.Live(self)
        self.db = db_link.Link(real)
        atexit.register(self.tray._close_camera)

    def _robot(self):
        robot_io = pick_engine.load_robot_io(self.root)
        return robot_io, tray_run.load_limits(self, robot_io)

    def _wait_pose_problem(self) -> str:
        """실제 장비: 촬영 대기 자세(home_joints_deg)에서 벗어나 있으면 이유 한 줄. 상태 포트만 읽고 움직이지 않는다."""
        if not self.real:
            return ""
        robot_io, limits = self._robot()
        if limits.home_joints_deg is None:
            return "촬영 대기 자세가 저장되어 있지 않습니다. robot에서 python 1_save_home.py real을 먼저 실행하세요."
        _, joints = robot_io.read_now(True, limits)
        diff = max(abs(a - b) for a, b in zip(joints, limits.home_joints_deg))
        if diff <= robot_io.HOME_TOL_DEG:
            return ""
        return f"로봇이 촬영 대기 자세가 아닙니다(관절 차이 최대 {diff:.1f}°, 허용 {robot_io.HOME_TOL_DEG}°). 「촬영 대기 자세로 보내기」를 누르세요."

    def _camera(self) -> tuple[dict, np.ndarray]:
        """(내부 값, 사진 찍는 자세의 카메라 → 사진 좌표). 교시한 「잡을 자세」가 있으면 그 자세의 것이다."""
        if tray_run.taught(self) is None:
            return self._camera_file()
        w = self.tray._tools()
        home = w["saved_home"]  # 저장한 값끼리 쓰므로 펜던트 TCP가 바뀌어도 같다
        return w["k"], self.tray._camera_at(w | {"limits": self._robot()[1]}, home, self._robot()[1].home_joints_deg)

    def _camera_file(self) -> tuple[dict, np.ndarray]:
        to_base = _load(self.root / "robot" / "2_to_base.py", "to_base_spots")
        return to_base.load_intrinsics(self.root / "robot" / "intrinsics.json"), to_base.load_extrinsic(self.root / "robot" / "T_base_cam.json")[0]

    def tray_run(self, body: dict) -> dict:
        _confirmed(body)
        return self.tray.run(body)

    def db_state(self, name: str = "") -> dict:
        return self.db.state(self.root / "main", self.tray._place()["tol"], name)

    def db_graph(self) -> dict:
        try:
            return self.db.graph(self.root / "main", self.tray._place()["tol"])
        except Exception as e:  # noqa: BLE001 이유를 화면에 보인다
            return {"ok": False, "reason": f"DB에서 읽지 못했습니다: {e}"}

    def connected(self, _body: dict) -> dict:
        """로봇과 카메라에 이어지는지. 화면이 몇 초마다 묻는다. 로봇은 움직이지 않는다. 장비를 쓰는 중이면 건드리지 않고 마지막 값을 준다."""
        if not self.real:
            return {"ok": True, "robot": "", "camera": "", "note": "연습 모드라 실제 장비에 연결하지 않습니다."}
        asking = self.probe.locked()  # 다른 탭이 확인하는 중이면 끝나기를 기다렸다가 그 결과를 같이 쓴다
        with self.probe:
            if not asking and not self.lock.locked():
                self.links = self._look_links()
        return self.links

    def _look_links(self) -> dict:
        if self.live.worker is not None:  # 카메라 화면이 켜져 있으면 거기서 읽은 것을 쓴다
            now = self.live.now
            return {"ok": True, "robot": "" if "x" in now else now.get("error") or None, "camera": "" if "jpg" in now else now.get("error") or None, "note": ""}
        robot = camera = ""
        robot_io, limits = self._robot()
        try:
            robot_io.read_now(True, limits)
        except (robot_io.SafetyError, SystemExit, OSError) as e:
            robot = str(e) or "로봇이 답하지 않습니다."
        if self.tray.camera is not None:  # 이미 이어져 있다
            return {"ok": True, "robot": robot, "camera": "", "note": ""}
        try:
            from mecheye.area_scan_3d_camera import Camera

            camera = "" if Camera.discover_cameras() else "카메라를 찾지 못했습니다. 전원과 랜선을 확인하세요."
        except ImportError:
            camera = "이 PC에 카메라 프로그램(Mech-Eye SDK)이 없습니다."
        return {"ok": True, "robot": robot, "camera": camera, "note": ""}

    def go_home(self, body: dict) -> dict:
        _confirmed(body)
        robot_io, limits = self._robot()
        robot = robot_io.connect(self.real, limits)
        try:
            if self.real and (why := self.tray.home_problem(robot.joints_deg())):
                raise robot_io.SafetyError(f"{why}. 펜던트로 그리퍼를 로봇 앞쪽으로 옮긴 뒤 다시 누르세요.")
            robot_io.move_home(robot, limits, xy_free=True)  # 놓을 곳은 robot.json의 X, Y 작업 범위 밖일 수 있다
        except robot_io.SafetyError as e:
            raise Reply(f"촬영 대기 자세로 가지 못했습니다: {e}") from None
        finally:
            robot.close()
        return {"ok": True, "reason": "촬영 대기 자세에 도착했습니다."}

    def image_path(self, name: str) -> Path | None:
        if name.startswith("work_"):
            return history.photo_path(self.root / "main", name[5:])
        return self.root / "main" / "captures" / f"{name}.png" if name in ("tray", "tray_map", "tray_after", "tray_slot") else None


GET_ROUTES = {"/api/tray": lambda app, body: app.tray.state(body), "/api/tray/cloud": lambda app, body: app.tray.cloud(body), "/api/teach": lambda app, body: app.live.state(body), "/api/connect": App.connected, "/api/parts": lambda app, body: app.tray.parts(body), "/api/history": lambda app, body: history.read(app.root / "main", app.tray._place()["tol"])}
POST_ROUTES = {
    "/api/home/go": App.go_home, "/api/tray/run": App.tray_run,
    "/api/tray/shoot": lambda app, body: app.tray.shoot(body), "/api/tray/pick": lambda app, body: app.tray.pick(body), "/api/tray/save": lambda app, body: app.tray.save(body),
    "/api/tray/load": lambda app, body: app.tray.load(body), "/api/tray/place": lambda app, body: app.tray.set_place(body), "/api/tray/here": lambda app, body: app.tray.here(body),
    "/api/tray/clear": lambda app, body: app.tray.clear_slots(body), "/api/tray/plan": lambda app, body: app.tray.plan(body),
    "/api/tray/goal": lambda app, body: app.tray.set_goal(body), "/api/history/clear": lambda app, body: history.clear(app.root / "main", body),
    "/api/teach/open": lambda app, body: app.live.open(body), "/api/teach/close": lambda app, body: app.live.close(body), "/api/teach/save": lambda app, body: app.live.save(body), "/api/teach/corners": lambda app, body: app.live.corners(body),
    "/api/tray/stop": lambda app, body: app.tray.stop(body),
}
ALONE = ("/api/home/go", "/api/tray/run", "/api/tray/shoot")  # 카메라를 쓰므로 위치 설정의 카메라 화면과 함께 할 수 없다
UNLOCKED = ("/api/tray/stop",)  # 정렬하는 중에도 받아야 한다


class Handler(SimpleHTTPRequestHandler):
    """정적 파일(app/)과 /api/. 다른 사이트에서 보낸 요청(로봇을 움직일 수 있다)은 Host·Origin·Content-Type으로 막는다."""

    app: App
    extensions_map: ClassVar[dict[str, str]] = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}  # Windows 레지스트리가 .js를 text/plain으로 주면 모듈 스크립트가 안 열린다

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, directory=str(APP_DIR), **kwargs)

    def log_message(self, format: str, *args) -> None:  # 요청마다 찍는 줄은 터미널을 덮는다
        return

    def end_headers(self) -> None:
        if not getattr(self, "path", "/").startswith("/api/"):  # 저장소를 새로 받은 뒤 브라우저가 기억한 옛 app.js를 쓰지 않게 매번 바뀌었는지 묻게 한다
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _send(self, status: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _local_host(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in (f"{HOST}:{port}", f"localhost:{port}")

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        return origin is None or origin == f"http://{self.headers.get('Host', '')}"

    def _call(self, func, body: dict, locked: bool) -> None:
        if locked and not self.app.lock.acquire(blocking=False):
            self._send(409, {"ok": False, "reason": BUSY})
            return
        reply = None
        if locked and urlparse(self.path).path not in NO_DEVICE:
            with self.app.probe:  # 연결을 확인하는 중이면 끝나기를 기다린다. 로봇과 카메라에 동시에 붙지 않게 한다
                pass
        try:
            reply = (200, func(self.app, body))
        except Reply as e:
            reply = (e.status, {"ok": False, "reason": e.reason})
        except SystemExit as e:  # robot·motion·gripper 함수는 사람에게 보일 안내를 SystemExit으로 낸다
            reply = (200, {"ok": False, "reason": str(e)})
        finally:
            if locked:
                self.app.lock.release()
            if reply is None:  # 예상 못 한 오류: 화면이 멈추지 않게 원문을 「자세히」로 답하고, 오류는 터미널에도 그대로 찍힌다
                error = sys.exc_info()[1]
                reply = (500, {"ok": False, "reason": f"앱 오류가 났습니다. {error}", "detail": traceback.format_exc()})
            self._send(*reply)

    def do_GET(self) -> None:
        if not self._local_host():
            self._send(403, {"ok": False, "reason": "이 컴퓨터의 주소(127.0.0.1)로만 열 수 있습니다."})
            return
        path = urlparse(self.path).path
        if path == "/api/db" or path.startswith("/api/db/") and path[8:] in db_link.VIEWS:
            self._call(lambda app, _body: app.db_state(path[8:]), {}, locked=False)
        elif path == "/api/db/graph":
            self._call(lambda app, _body: app.db_graph(), {}, locked=False)
        elif path in GET_ROUTES:
            self._call(GET_ROUTES[path], {}, locked=False)
        elif path.startswith("/api/image/"):
            self._image(path.rsplit("/", 1)[-1])
        elif path.startswith("/api/"):
            self._send(404, {"ok": False, "reason": "없는 주소입니다."})
        else:
            super().do_GET()

    def _image(self, name: str) -> None:
        path = self.app.image_path(name)
        if path is None or not path.exists():
            self._send(404, {"ok": False, "reason": "그림이 아직 없습니다."})
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg" if path.suffix == ".jpg" else "image/png")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict | None:
        length = int(self.headers.get("Content-Length") or 0)
        if length > BODY_MAX:
            return None
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    def do_POST(self) -> None:
        json_type = self.headers.get("Content-Type", "").split(";")[0].strip() == "application/json"
        if not (self._local_host() and self._same_origin() and json_type):
            self._send(403, {"ok": False, "reason": "이 앱 화면에서 보낸 요청만 받습니다."})
            return
        path = urlparse(self.path).path
        func = POST_ROUTES.get(path)
        if func is None:
            self._send(404, {"ok": False, "reason": "없는 주소입니다."})
            return
        body = self._body()
        if body is None:
            self._send(400, {"ok": False, "reason": "요청 내용이 JSON 객체가 아닙니다."})
            return
        if path in ALONE and self.app.live.worker is not None:
            self._send(200, {"ok": False, "reason": "위치 설정이 카메라를 쓰고 있습니다. 설정에서 「카메라 끄기」를 누른 뒤 다시 하세요."})
            return
        self._call(func, body, locked=path not in UNLOCKED)


def make_server(app: App, port: int = PORT) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"app": app})
    server = ThreadingHTTPServer((HOST, port), handler)
    server.app = app
    return server


def main() -> None:
    args = sys.argv[1:]
    real, nooffset = "real" in args, "nooffset" in args
    port = int(args[args.index("--port") + 1]) if "--port" in args else PORT
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    server = make_server(App(ROOT, real, nooffset), port)
    url = f"http://{HOST}:{server.server_address[1]}/"
    print(f"여러 부품 정렬 — {'실제 장비' if real else '연습'} 모드{', robot 보정 없음(nooffset)' if nooffset else ''}: {url}tray.html  (끝내려면 이 창에서 Ctrl+C)")
    if "--no-browser" not in args:
        webbrowser.open(url + "tray.html")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    try:
        server.app.tray.halt = True
        if server.app.lock.locked():
            print("로봇이 하던 부품까지 마치고 끝냅니다. 기다리지 않고 바로 끝내려면 Ctrl+C를 한 번 더 누르세요.")
            while server.app.lock.locked():
                time.sleep(0.2)
        closing = threading.Thread(target=lambda: (server.app.live.close(), server.app.tray._close_camera()), daemon=True)
        closing.start()
        closing.join(5)  # 카메라가 답하지 않아도 창이 멈춰 있지 않게 한다
    except KeyboardInterrupt:
        pass
    print("앱을 끝냈습니다.", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
