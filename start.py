"""한 줄로 켜기. python start.py 하나만 치면 시작 화면이 열리고, 거기서 프로그램을 고른다.

- 정렬 앱(rotation_check)과 파지 화면(practice_code)을 연다
- 카메라와 로봇은 한 번에 한 프로그램만 쓸 수 있어, 하나가 켜져 있으면 다른 것을 켜지 않는다. 켜진 것을 자동으로 끄지도 않는다(로봇이 움직이는 중일 수 있다)
- 이 파일은 로봇을 움직이지 않는다. 끝내려면 이 창에서 Ctrl+C
"""

import importlib.metadata
import importlib.util
import json
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT, PORT = Path(__file__).resolve().parent, 8760
LAB = (ROOT.parent / "team-robot-lab" / "code", ROOT.parent / "code")  # practice_code/pick_align.py가 찾는 자리와 같다
NEEDS = ROOT / "requirements.txt"
OPTIONAL = {"pymysql"}  # 없어도 정렬은 된다. 기록을 MariaDB에 넣을 때만 쓴다
# 이름: (폴더, 파일, 실제 장비 포트, 연습 포트, 켜진 뒤 열 주소)
APPS = {
    "align": ("정렬 앱", ROOT / "rotation_check" / "main", ["rotation_check_app.py", "--no-browser"], 8765, 8765, "tray.html"),
    "grip": ("파지 화면", ROOT / "practice_code", ["screen.py"], 8770, 8771, ""),
}
running: dict[str, tuple[subprocess.Popen, bool]] = {}  # 이름: (프로세스, 실제 장비인지)


def busy(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def state() -> dict:
    for name in [n for n, (p, _) in running.items() if p.poll() is not None]:
        del running[name]
    return {"ok": True, "running": {n: {"real": real, "url": address(n, real)} for n, (_, real) in running.items()}, "lab": any((p / "D6" / "robot_io.py").exists() for p in LAB)}


def address(name: str, real: bool) -> str:
    return f"http://127.0.0.1:{APPS[name][3 if real else 4]}/{APPS[name][5]}"


def start(name: str, real: bool) -> dict:
    title, folder, args, *_ = APPS[name]
    now = state()
    if now["running"]:
        other = next(iter(now["running"]))
        if other == name and now["running"][name]["real"] == real:
            return now | {"url": address(name, real)}
        return {"ok": False, "reason": f"「{APPS[other][0]}」이 켜져 있습니다. 로봇이 멈췄는지 보고 「끄기」를 누른 뒤 다시 여세요."}
    if name == "grip" and not now["lab"]:
        return {"ok": False, "reason": f"파지 화면에는 수업 저장소가 필요합니다. {LAB[0].parent} 자리에 team-robot-lab 폴더를 두세요."}
    if real and importlib.util.find_spec("mecheye") is None:
        return {"ok": False, "reason": "실제 카메라용 패키지가 없습니다. pip install -r requirements-device.txt 를 실행하고 다시 여세요."}
    for other in APPS.values():
        if port := next((p for p in other[3:5] if busy(p)), None):
            return {"ok": False, "reason": f"{port}번 주소를 다른 창에서 켠 「{other[0]}」이 쓰고 있습니다. 그 창에서 Ctrl+C로 끄고 다시 여세요."}
    proc = subprocess.Popen([sys.executable, *args, *(["real"] if real else [])], cwd=folder, creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))  # 이 창의 Ctrl+C가 일하는 앱에 바로 가지 않게 한다
    running[name] = (proc, real)
    for _ in range(120):
        if busy(APPS[name][3 if real else 4]):
            return state() | {"url": address(name, real)}
        if proc.poll() is not None:
            break
        time.sleep(0.25)
    return {"ok": False, "reason": f"「{title}」이 켜지지 않았습니다. python start.py를 친 창에 나온 이유를 보세요."}


def working(name: str, real: bool) -> bool:
    """앱이 로봇이나 카메라를 쓰는 중인가. 답이 없으면 쓰는 중으로 본다."""
    path = "api/tray" if name == "align" else "api/state"
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{APPS[name][3 if real else 4]}/{path}", timeout=3) as r:
            now = json.load(r)
        return now["busy"] if name == "align" else now["phase"] != "off"
    except (OSError, ValueError, KeyError):
        return True


def stop(name: str) -> dict:
    now = state()
    if name in running:
        if working(name, running[name][1]):
            return {"ok": False, "reason": f"「{APPS[name][0]}」이 일하는 중이라 끄지 않았습니다. 그 화면에서 작업을 끝내거나 멈춘 뒤 다시 끄세요. 급하면 비상정지를 누르세요.", "running": now["running"]}
        proc = running.pop(name)[0]
        proc.terminate()
        proc.wait(10)
    return state()


class Reply(BaseHTTPRequestHandler):
    def _mine(self) -> bool:  # 다른 사이트가 이 주소로 보내는 요청은 받지 않는다
        host = self.headers.get("Host")
        return host in (f"127.0.0.1:{PORT}", f"localhost:{PORT}") and self.headers.get("Origin") in (None, f"http://{host}")

    def _json(self, data: dict) -> None:
        self._send("application/json", json.dumps(data, ensure_ascii=False).encode())

    def _send(self, kind: str, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self._mine():
            return self.send_error(403)
        if self.path == "/api":
            return self._json(state())
        if self.path == "/":
            return self._send("text/html", (ROOT / "start.html").read_bytes())
        self.send_error(404)

    def do_POST(self) -> None:
        if not self._mine():
            return self.send_error(403)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            name, real = body["name"], body.get("real") is True
            assert name in APPS
        except (ValueError, KeyError, TypeError, AssertionError):
            return self.send_error(400)
        self._json(start(name, real) if self.path == "/api/start" else stop(name))

    def log_message(self, *_args) -> None:
        pass


def packages() -> tuple[list[str], list[str]]:
    """requirements.txt와 견줘 (없는 패키지, 버전이 다른 패키지)."""
    lost, other = [], []
    for line in NEEDS.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, want = line.strip().split("==")
        try:
            if (now := importlib.metadata.version(name)) != want:
                other.append(f"{name} {now}(목록은 {want})")
        except importlib.metadata.PackageNotFoundError:
            lost.append(name)
    return lost, other


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.version_info < (3, 11):
        raise SystemExit(f"Python 3.11 이상이 필요합니다. 지금은 {sys.version.split()[0]}입니다.")
    lost, other = packages()
    if lost:
        print(f"없는 패키지를 설치합니다: {', '.join(lost)}")
        if subprocess.call([sys.executable, "-m", "pip", "install", "-r", str(NEEDS)]):
            if set(lost) - OPTIONAL:
                raise SystemExit("설치하지 못했습니다. 인터넷 연결을 확인하고 다시 실행하세요.")
            print(f"{', '.join(lost)} 없이 켭니다. 기록은 CSV에만 남습니다.")
    elif other:  # 쓰던 환경을 묻지 않고 바꾸지 않는다
        print(f"목록과 버전이 다른 패키지가 있습니다: {', '.join(other)}. 맞추려면 python -m pip install -r requirements.txt")
    try:
        if busy(PORT):
            raise OSError
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Reply)
    except OSError:
        raise SystemExit(f"이미 켜져 있습니다. 브라우저에서 http://127.0.0.1:{PORT} 을 여세요.") from None
    print(f"시작 화면: http://127.0.0.1:{PORT}  (끝내려면 이 창에서 Ctrl+C. 켜 둔 프로그램도 함께 꺼집니다)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{PORT}")
    while True:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            if all([(got := stop(name))["ok"] or print(got["reason"]) for name in list(running)]):
                break
    server.server_close()


if __name__ == "__main__":
    main()
