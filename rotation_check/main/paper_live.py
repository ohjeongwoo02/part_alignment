"""각도기 용지 붙이기 안내 — 손목 카메라 화면을 계속 보여 주며 용지를 어느 쪽으로 옮기고 돌릴지 알려 준다. 로봇은 움직이지 않는다(관절값만 읽는다).

실행: python paper_live.py          실제 카메라. 브라우저에 화면이 열린다
      python paper_live.py test     카메라 없이 가상 용지로 자체 점검한다
- 로봇이 촬영 대기 자세(robot.json home_joints_deg)에 있어야 화면 위치를 로봇 좌표로 바꿀 수 있다. 아니면 안내하지 않는다
- 화면은 작업대를 위에서 똑바로 본 모양으로 편 것이다. 위쪽이 로봇 X+, 왼쪽이 Y+
- 놓는 자리는 「여러 부품 정렬」의 1번 칸(tray_place.json)이다. 집는 자리는 PICK
- 용지는 0° 눈금이 X+, Y+, X-, Y- 가운데 가까운 쪽을 보게 맞춘다. 로봇 각도 = 용지 눈금 + zero(0° 눈금이 향한 로봇 각도)
- 용지는 protractor/protractor_A4.pdf를 인쇄한 것이다(배율 94~103%까지 찾는다). 기준 그림 protractor/protractor.png는 같은 코드가 만든다
- 켜져 있는 동안 카메라를 붙잡고 있으므로 다른 앱에서 찍을 수 없다. 화면의 「끝내기」로 끈다
"""

import base64
import json
import math
import sys
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROBOT_DIR = HERE.parent / "robot"
sys.path.insert(0, str(ROBOT_DIR))
import robot_io  # noqa: E402

PORT = 8770
SCALE = 2  # 편 화면의 1 mm당 픽셀
TABLE_Z = -119.0  # 작업대 높이. 12/28·12/29 실제 깊이 사진에서 잰 값
R = 88.0  # 각도기 원의 반지름
PICK = (300.0, -200.0)  # 집는 자리 가운데. 놓는 자리 원과 겹치지 않고 카메라에 다 보이는 곳
APART_MM = 2 * R + 4  # 두 용지의 가운데가 이보다 가까우면 원이 겹친다
MOVE_OK_MM, TURN_OK_DEG = 2.0, 1.0  # 이 안이면 맞은 것으로 본다
SCORE_MIN = 0.45  # 기준 그림과 이만큼은 닮아야 용지로 본다
RIVAL_GAP = 0.15  # 숫자가 맞는 정도(완전히 맞으면 1)가 둘째로 맞는 방향과 이만큼은 달라야 방향을 안다고 본다
SIZES = (1.0, 0.97, 0.94, 1.03)  # 인쇄 배율 후보. 12/29에 붙인 용지는 「용지에 맞춤」으로 약 97%로 인쇄돼 있었다
STEPS = 720  # 한 바퀴를 나누는 수


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def ink(gray: np.ndarray) -> np.ndarray:
    """종이보다 어두운 가는 선만 남긴다(0~1). 조명 얼룩과 그림자는 빠진다."""
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)).astype(np.float32)
    return cv2.GaussianBlur(np.clip((paper - gray) / np.maximum(paper, 20), 0, 1), (0, 0), 1.0)


class Finder:
    """편 화면에서 각도기 원의 가운데와 0° 방향을 찾는다."""

    def __init__(self, png: Path) -> None:
        page = cv2.imdecode(np.fromfile(png, np.uint8), cv2.IMREAD_GRAYSCALE)  # 한글 경로에서도 읽는다
        cx, cy, half = 105 * 4, (297 - 155) * 4, 92 * 4  # protractor.py의 CX, CY
        page = page[cy - half : cy + half, cx - half : cx + half]
        self.art = cv2.resize(page, None, fx=SCALE / 4, fy=SCALE / 4, interpolation=cv2.INTER_AREA)
        self.mid = (len(self.art) - 1) / 2
        self.ink = ink(self.art)
        yy, xx = np.indices(self.art.shape)
        far = np.hypot(xx - self.mid, yy - self.mid) / SCALE
        self.disk = (far < R + 2).astype(np.uint8)
        polar = self._polar(self.ink, (self.mid, self.mid))[0]
        # 10° 돌려도 같은 눈금과 선은 빼고 숫자만 남긴다
        self.ticks = polar.reshape(36, STEPS // 36, -1).mean(0)
        self.ticks -= self.ticks.mean(0)
        self.digits = polar - np.mean([np.roll(polar, i * STEPS // 36, axis=0) for i in range(36)], axis=0)
        # 방향을 모르는 채 원을 찾기 위한 그림: 반지름마다 평균 낸 것(가로세로 1 mm)
        ring = np.array([self.ink[(far >= i) & (far < i + 0.5)].mean() for i in np.arange(0, R + 2, 0.5)])
        yy, xx = np.indices((187, 187)) - 93
        self.rings = {}
        for size in SIZES:
            far = np.hypot(xx, yy) / size
            area = (far < R + 1).astype(np.float32)
            self.rings[size] = (np.interp(far, np.arange(0, R + 2, 0.5) + 0.25, ring).astype(np.float32) * area, area)
        self.size = SIZES[0]  # 마지막으로 맞은 인쇄 배율

    @staticmethod
    def _polar(img: np.ndarray, mid, size: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """(각도, 반지름) 그림과, 화면 안쪽인지. 각도는 화면 오른쪽이 0, 반시계가 +."""
        a = np.arange(STEPS)[:, None] * 2 * np.pi / STEPS
        r = np.arange(24, R + 2, 0.5)[None] * SCALE * size
        x, y = (mid[0] + r * np.cos(a)).astype(np.float32), (mid[1] - r * np.sin(a)).astype(np.float32)
        h, w = img.shape
        return cv2.remap(img, x, y, cv2.INTER_LINEAR), ((x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1)).astype(np.float32)

    def _centers(self, lines: np.ndarray, seen: np.ndarray, print_size: float) -> list[tuple[float, float]]:
        """원이 있을 만한 가운데 후보(편 화면 픽셀). 보이는 부분만으로 닮은 정도를 낸다."""
        ring, area = self.rings[print_size]
        pad = 60  # 원이 화면 밖으로 조금 나가도 찾는다
        size = (lines.shape[1] // SCALE, lines.shape[0] // SCALE)
        i = cv2.copyMakeBorder(cv2.resize(lines * seen, size, interpolation=cv2.INTER_AREA), pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        m = cv2.copyMakeBorder(cv2.resize(seen, size, interpolation=cv2.INTER_AREA), pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        f = lambda img, kernel: cv2.filter2D(img, cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT)
        n = np.maximum(f(m, area), 1)
        si, sk = f(i, area), f(m, ring)
        var = np.maximum(f(i * i, area) - si * si / n, 1e-3) * np.maximum(f(m, ring * ring) - sk * sk / n, 1e-3)
        score = (f(i, ring) - si * sk / n) / np.sqrt(var)
        score[n < 0.5 * area.sum()] = -1  # 원이 절반도 안 보이면 찾지 않는다
        out = []
        for _ in range(3):
            _, best, _, (x, y) = cv2.minMaxLoc(score)
            if best < 0.15:
                break
            out.append(((x - pad + 0.5) * SCALE - 0.5, (y - pad + 0.5) * SCALE - 0.5))
            cv2.circle(score, (x, y), 40, -1, -1)
        return out

    def find(self, gray: np.ndarray, seen: np.ndarray) -> list[dict]:
        """용지마다 {u, v(편 화면 픽셀), deg(화면에서 0° 눈금의 방향, 오른쪽 0·반시계 +), score, sure}."""
        paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        usable = seen > 0
        bright = usable & (paper > 0.5 * np.median(paper[usable]))  # 그리퍼와 손은 뺀다
        mask = cv2.erode(bright.astype(np.uint8), np.ones((9, 9), np.uint8), borderValue=0)
        lines = ink(gray) * mask
        for size in sorted(SIZES, key=lambda q: q != self.size):  # 지난번에 맞은 배율부터 본다
            found = self._fit(lines, mask, size)
            if found:
                self.size = size
                return found
        return []

    def _fit(self, lines: np.ndarray, mask: np.ndarray, size: float) -> list[dict]:
        found: list[dict] = []
        for u, v in self._centers(lines, mask.astype(np.float32), size):
            # 눈금은 10°마다 같으므로 그 안에서 몇 도 돌았는지만 먼저 맞춘다. 가운데가 아직 1 mm쯤 틀릴 수 있어 둘을 해 본다
            phase = self._phase(lines, mask, u, v, size)
            best = max((q for q in (self._refine(lines, mask, u, v, d, size) for d in phase) if q), key=lambda q: q["score"], default=None)
            if best is None or best["score"] < SCORE_MIN:
                continue
            # 가운데를 맞춘 뒤 숫자만으로 36방향을 다시 비교한다
            turns = self._turns(lines, mask, best["u"], best["v"], best["size"])
            each = turns[(round(best["deg"] * STEPS / 360) + np.arange(36) * STEPS // 36) % STEPS]
            order = np.argsort(-each)
            best["deg"] = wrap(best["deg"] + 10.0 * int(order[0]))
            best["gap"] = float(each[order[0]] - each[order[1]])
            best["sure"] = best["gap"] >= RIVAL_GAP
            if all(math.hypot(best["u"] - q["u"], best["v"] - q["v"]) > 60 * SCALE for q in found):
                found.append(best)
        return found

    def _phase(self, lines, mask, u: float, v: float, size: float) -> list[float]:
        """10° 반복 무늬(눈금과 선)가 맞는 각도 후보 둘(0~10°)."""
        polar, inside = self._polar(lines, (u, v), size)
        inside *= self._polar(mask.astype(np.float32), (u, v), size)[0] > 0.5
        n = STEPS // 36
        fold = (polar * inside).reshape(36, n, -1).sum(0) / np.maximum(inside.reshape(36, n, -1).sum(0), 1)
        fold -= fold.mean(0)
        score = np.array([(np.roll(self.ticks, i, axis=0) * fold).sum() for i in range(n)])
        first = int(score.argmax())
        score[(first + np.arange(-3, 4)) % n] = -np.inf
        return [first * 360 / STEPS, int(score.argmax()) * 360 / STEPS]

    def _turns(self, lines, mask, u: float, v: float, size: float) -> np.ndarray:
        """0.5°마다 숫자가 얼마나 맞는지. 맞는 방향이 1에 가깝다."""
        polar, inside = self._polar(lines, (u, v), size)
        inside *= self._polar(mask.astype(np.float32), (u, v), size)[0] > 0.5
        corr = lambda a, b: np.fft.irfft(np.fft.rfft(a, axis=0) * np.conj(np.fft.rfft(b, axis=0)), STEPS, axis=0).sum(1)
        fold = lambda a: np.tile(a.reshape(36, STEPS // 36, -1).sum(0), (36, 1))
        polar = (polar - fold(polar * inside) / np.maximum(fold(inside), 1)) * inside  # 보이는 곳끼리 10° 반복 무늬를 뺀다
        got = corr(polar, self.digits) / np.sqrt(np.maximum(corr(inside, self.digits**2), 0.05 * (self.digits**2).sum()))
        return got / max(float(got.max()), 1e-6)

    def _refine(self, lines, mask, u: float, v: float, deg: float, size: float) -> dict | None:
        c, s = size * math.cos(math.radians(deg)), size * math.sin(math.radians(deg))
        warp = np.array([[c, s, u - c * self.mid - s * self.mid], [-s, c, v + s * self.mid - c * self.mid]], np.float32)
        stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 1e-4)
        try:
            _, warp = cv2.findTransformECC(self.ink, lines, warp, cv2.MOTION_AFFINE, stop, mask, 5)
        except cv2.error:  # 겹치는 곳이 없으면 맞추지 못한다
            return None
        size = math.sqrt(abs(np.linalg.det(warp[:, :2])))
        if not min(SIZES) - 0.02 < size < max(SIZES) + 0.02:
            return None
        whole, how = self.ink.shape[::-1], cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        got = cv2.warpAffine(lines, warp, whole, flags=how)
        use = (cv2.warpAffine(mask, warp, whole, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) & self.disk) > 0
        if use.sum() < 0.4 * self.disk.sum():
            return None
        a, b = cv2.GaussianBlur(got, (0, 0), 1.0)[use], cv2.GaussianBlur(self.ink, (0, 0), 1.0)[use]
        if a.std() < 1e-5:
            return None
        u, v = warp @ np.array([self.mid, self.mid, 1.0])
        return {"u": float(u), "v": float(v), "deg": math.degrees(math.atan2(warp[0, 1] - warp[1, 0], warp[0, 0] + warp[1, 1])), "size": size, "score": float(np.corrcoef(a, b)[0, 1])}


class View:
    """카메라 사진 → 작업대를 똑바로 내려다본 화면. 위쪽이 X+, 왼쪽이 Y+."""

    def __init__(self, k: dict, t: np.ndarray, w: int = 1280, h: int = 1024) -> None:
        corner = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        ray = np.c_[(corner[:, 0] - k["cx"]) / k["fx"], (corner[:, 1] - k["cy"]) / k["fy"], np.ones(4)] @ t[:3, :3].T
        xy = t[:2, 3] + ray[:, :2] * ((TABLE_Z - t[2, 3]) / ray[:, 2])[:, None]
        (_, y0), (self.x1, self.y1) = xy.min(0), xy.max(0)
        x0 = xy[:, 0].min()
        self.size = (int((self.y1 - y0) * SCALE), int((self.x1 - x0) * SCALE))
        self.h = cv2.getPerspectiveTransform(corner, np.float32(np.c_[self.y1 - xy[:, 1], self.x1 - xy[:, 0]] * SCALE))
        self.seen = cv2.erode(cv2.warpPerspective(np.full((h, w), 255, np.uint8), self.h, self.size), np.ones((5, 5), np.uint8), borderValue=0)

    def flat(self, color: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(color, self.h, self.size, flags=cv2.INTER_AREA)

    def to_base(self, u: float, v: float) -> tuple[float, float]:
        return self.x1 - v / SCALE, self.y1 - u / SCALE

    def to_px(self, x: float, y: float) -> tuple[float, float]:
        return (self.y1 - y) * SCALE, (self.x1 - x) * SCALE


def targets() -> dict:
    place = json.loads((HERE / "tray_place.json").read_text(encoding="utf-8"))
    return {"pick": PICK, "place": (float(place["x"]), float(place["y"]))}


def advise(view: View, found: list[dict], step: str, goal: dict) -> dict:
    """찾은 용지를 집는 자리·놓는 자리에 나누고 얼마나 옮기고 돌릴지 정한다. right, up은 화면 기준 mm, turn은 반시계 +°."""
    sheets = []
    for q in found:
        x, y = view.to_base(q["u"], q["v"])
        sheets.append(q | {"x": x, "y": y, "base_deg": wrap(q["deg"] - 90)})  # 화면 위쪽(90°)이 X+다
    out: dict = {"pick": None, "place": None}
    far = lambda q, name: math.hypot(q["x"] - goal[name][0], q["y"] - goal[name][1])
    if step == "pick":
        out["pick"] = min(sheets, key=lambda q: far(q, "pick"), default=None)
    else:  # 이미 붙인 용지는 집는 자리에 가장 가까운 것이다. 나머지가 지금 붙이는 용지다
        fixed = min((q for q in sheets if far(q, "pick") < 30), key=lambda q: far(q, "pick"), default=None)
        out["pick"] = fixed
        out["place"] = min((q for q in sheets if q is not fixed), key=lambda q: far(q, "place"), default=None)
    for name, q in out.items():
        if q:
            q["right"], q["up"], q["turn"] = q["y"] - goal[name][1], goal[name][0] - q["x"], wrap(round(q["base_deg"] / 90) * 90 - q["base_deg"])
            q["zero"] = int(wrap(round(q["base_deg"] / 90) * 90))
            q["ok"] = q["sure"] and math.hypot(q["right"], q["up"]) <= MOVE_OK_MM and abs(q["turn"]) <= TURN_OK_DEG
    return out


def load_view() -> View:
    k = json.loads((ROBOT_DIR / "intrinsics.json").read_text(encoding="utf-8"))
    return View(k, np.array(json.loads((ROBOT_DIR / "T_base_cam.json").read_text(encoding="utf-8"))["T_base_cam"]))


class Live:
    def __init__(self) -> None:
        self.view, self.finder = load_view(), Finder(HERE.parents[1] / "protractor" / "protractor.png")
        self.limits = robot_io.load_limits(ROBOT_DIR / "robot.json")
        self.step, self.stop = "pick", threading.Event()
        self.state: dict = {"seq": 0, "error": "카메라에 연결하는 중입니다."}

    def _fail(self, text: str) -> None:
        self.state = {"seq": self.state["seq"] + 1, "error": text}

    def _pose_problem(self, robot) -> str:
        try:
            now = robot.joints_deg()
        except robot_io.SafetyError as e:
            return f"로봇 자세를 읽지 못해 안내를 멈췄습니다. {e}"
        off = max(abs(a - b) for a, b in zip(now, self.limits.home_joints_deg))
        return "" if off <= robot_io.HOME_TOL_DEG else f"로봇이 촬영 대기 자세가 아닙니다(관절이 최대 {off:.1f}° 다름). 이 자세에서는 용지 위치를 잴 수 없습니다."

    def run(self) -> None:
        while not self.stop.is_set():
            camera = robot = None
            try:
                from mecheye.area_scan_3d_camera import Camera, Frame2D

                robot = robot_io.RealRobot(self.limits.ip, False)  # 상태만 읽는다. 이동 명령은 보낼 수 없다
                robot.wait_ready()
                infos = Camera.discover_cameras()
                camera = Camera()
                if not infos or not camera.connect(infos[0]).is_ok():
                    raise RuntimeError("카메라에 연결하지 못했습니다. 다른 앱이 카메라를 쓰고 있으면 끄세요. 자동으로 다시 시도합니다.")
                while not self.stop.is_set():
                    frame = Frame2D()
                    if not camera.capture_2d(frame).is_ok():
                        raise RuntimeError("사진을 찍지 못했습니다. 자동으로 다시 연결합니다.")
                    self.update(frame.get_color_image().data(), self._pose_problem(robot))
            except Exception as e:  # 화면이 멈추지 않게 이유를 보여 주고 다시 연결한다
                self._fail(str(e))
                self.stop.wait(3)
            finally:
                if camera is not None:
                    camera.disconnect()
                if robot is not None:
                    robot.close()

    def update(self, color: np.ndarray, problem: str) -> None:
        flat, goal, step = self.view.flat(color), targets(), self.step
        found = [] if problem else self.finder.find(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), self.view.seen)
        level = np.percentile(flat[self.view.seen > 0], 90)
        _, jpg = cv2.imencode(".jpg", cv2.convertScaleAbs(flat, alpha=min(3.0, 225 / max(level, 1))), [cv2.IMWRITE_JPEG_QUALITY, 85])
        close = math.dist(goal["pick"], goal["place"]) < APART_MM
        self.state = {
            "seq": self.state["seq"] + 1, "error": "", "problem": problem, "step": step, "size": self.view.size, "scale": SCALE, "r": R,
            "warn": "「여러 부품 정렬」의 놓는 위치가 집는 자리와 너무 가까워 두 용지의 원이 겹칩니다." if close else "",
            "goal": {name: {"x": x, "y": y, "px": self.view.to_px(x, y)} for name, (x, y) in goal.items()},
            "sheets": advise(self.view, found, step, goal), "jpg": base64.b64encode(jpg).decode(),
        }


def serve(live: Live) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:
            return

        def _send(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _mine(self) -> bool:  # 다른 웹페이지가 이 앱을 부르지 못하게 한다
            host = self.headers.get("Host", "")
            return host in (f"127.0.0.1:{PORT}", f"localhost:{PORT}") and self.headers.get("Origin") in (None, f"http://{host}")

        def do_GET(self) -> None:
            if not self._mine():
                self._send(403, "text/plain", b"")
            elif self.path == "/state":
                self._send(200, "application/json", json.dumps(live.state, ensure_ascii=False).encode())
            elif self.path == "/":
                self._send(200, "text/html; charset=utf-8", (HERE / "app" / "paper.html").read_bytes())
            elif self.path == "/app.css":
                self._send(200, "text/css", (HERE / "app" / "app.css").read_bytes())
            else:
                self._send(404, "text/plain", b"")

        def do_POST(self) -> None:
            if not self._mine():
                self._send(403, "text/plain", b"")
                return
            if self.path in ("/step/pick", "/step/place"):
                live.step = self.path.rsplit("/", 1)[-1]
            elif self.path == "/quit":
                live.stop.set()
                threading.Thread(target=server.shutdown, daemon=True).start()
            else:
                self._send(404, "text/plain", b"")
                return
            self._send(200, "application/json", b"{}")

    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    worker = threading.Thread(target=live.run)
    worker.start()
    print(f"용지 붙이기 안내: http://127.0.0.1:{PORT}/  (끝내려면 화면의 「끝내기」나 Ctrl+C)", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{PORT}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        live.stop.set()
        worker.join()  # 카메라 연결을 끊고 끝낸다
        server.server_close()


def test() -> None:
    """가상 용지를 실제 카메라 위치에서 찍은 것처럼 그려, 넣은 위치·각도를 되찾는지 본다."""
    view = load_view()
    finder = Finder(HERE.parents[1] / "protractor" / "protractor.png")
    art = cv2.imdecode(np.fromfile(HERE.parents[1] / "protractor" / "protractor.png", np.uint8), cv2.IMREAD_GRAYSCALE)
    back = np.linalg.inv(view.h)

    def shot(poses, hide=None, seed=0, size=1.0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        img = np.full((1024, 1280), 105, np.uint8)
        for x, y, deg in poses:
            c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            page = np.diag([size, size, 1]) @ np.array([[0.25, 0, -105], [0, -0.25, 142], [0, 0, 1]])  # 그림 픽셀 → 용지 mm(원 가운데가 0)
            base = np.array([[c, -s, x], [s, c, y], [0, 0, 1]])
            flat = np.array([[0, -SCALE, view.y1 * SCALE], [-SCALE, 0, view.x1 * SCALE], [0, 0, 1]])
            h = back @ flat @ base @ page
            on = cv2.warpPerspective(np.full(art.shape, 255, np.uint8), h, (1280, 1024))
            img = np.where(on > 127, (30 + cv2.warpPerspective(art, h, (1280, 1024), flags=cv2.INTER_AREA) * 0.35).astype(np.uint8), img)
        cv2.rectangle(img, (60, 800), (560, 1024), 12, -1)  # 그리퍼
        cv2.rectangle(img, (660, 800), (1250, 1024), 12, -1)
        if hide:
            cv2.ellipse(img, hide, (130, 70), 30, 0, 360, 60, -1)  # 손
        img = cv2.GaussianBlur(img, (0, 0), 0.8) * np.linspace(0.8, 1.1, 1280)[None]
        return np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)

    see = lambda img: finder.find(view.flat(img), view.seen)
    goal = {"pick": PICK, "place": (311.0, -7.0)}

    def one(n: int) -> tuple[float, float, float]:
        rng = np.random.default_rng(n)
        x, y, deg = PICK[0] + rng.uniform(-25, 25), PICK[1] + rng.uniform(-15, 60), rng.uniform(-180, 180)
        q = advise(view, see(shot([(x, y, deg)], (420, 300) if n % 3 == 0 else None, n)), "pick", goal)["pick"]
        assert q and q["sure"], (n, x, y, deg, q)
        move, turn = math.hypot(q["x"] - x, q["y"] - y), abs(wrap(q["base_deg"] - deg))
        assert move < 0.7 and turn < 0.4, (n, move, turn)
        return move, turn, -q["gap"]

    with ThreadPoolExecutor(4) as pool:
        worst = np.max(list(pool.map(one, range(24))), axis=0)
    # 화면 기준 지시: Y가 5 크면 화면에서 왼쪽에 있으니 오른쪽으로, X가 8 크면 위에 있으니 아래로, +10° 돌아 있으면 시계 방향으로
    q = advise(view, see(shot([(PICK[0] + 8, PICK[1] + 5, 10)])), "pick", goal)["pick"]
    assert abs(q["right"] - 5) < 0.7 and abs(q["up"] + 8) < 0.7 and abs(q["turn"] + 10) < 0.4 and not q["ok"], q
    # 두 장: 놓는 자리 용지가 나중에 위에 올라간다. 놓는 자리는 화면 끝에 조금 잘린다
    both = advise(view, see(shot([(*PICK, 0.3), (312.0, -8.0, -0.5)])), "place", goal)
    assert both["pick"] and both["place"] and both["place"]["ok"], both
    # 줄어 인쇄된 용지를 글자가 똑바로 보이게(0° 눈금이 Y-) 붙인 것. 12/29 실제 용지와 같은 상태다
    q = advise(view, see(shot([(298, -202, -89.4)], size=0.963)), "pick", goal)["pick"]
    assert q["zero"] == -90 and abs(q["turn"] + 0.6) < 0.3 and abs(q["size"] - 0.963) < 0.01 and abs(q["x"] - 298) < 0.7, q
    assert not see(shot([])), "빈 작업대에서 용지를 찾았다"
    print(f"통과: 24장에서 위치 오차 최대 {worst[0]:.2f} mm, 각도 오차 최대 {worst[1]:.2f}°, 방향 차이 최소 {-worst[2]:.2f}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    test() if sys.argv[1:] == ["test"] else serve(Live())
