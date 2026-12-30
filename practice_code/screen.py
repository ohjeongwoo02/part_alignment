"""작업 화면 서버. 브라우저 화면에 카메라를 실시간으로 보여 주고, 화면의 버튼으로 pick_align.py를 돌린다.

실행: python screen.py          연습. 가짜 부품 세 개로 화면을 본다. 카메라와 로봇이 없어도 된다
      python screen.py real     실제 카메라와 로봇
브라우저에 http://127.0.0.1:8770 (연습은 8771)이 열린다. 이 노트북에서만 열린다. 끌 때는 이 창에서 Ctrl+C.

집는 방법은 python pick_align.py auto real check와 똑같다. 그 코드를 그대로 부르고, Enter를 누르던 것만 화면 버튼으로 바꿨다.
이동 중에는 이 프로그램으로 멈출 수 없다. 펜던트 비상정지를 누른다.
"""

import builtins
import json
import math
import os
import re
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

import anypart
import pick_align as P
import sim

HERE = Path(__file__).resolve().parent
REAL = sys.argv[1:] == ["real"]
PORT = 8770 if REAL else 8771  # 주소가 달라 연습 기록과 실제 기록이 섞이지 않는다
LOOK_EVERY_S = 1.5             # 기다리는 동안 이 간격으로 부품 이름과 각도를 다시 잰다
STILL_MM = 4.0                 # 연속으로 할 때, 물건들이 이보다 덜 움직였으면 손을 다 뺀 것으로 본다
COUNT_S = 3                    # 연속으로 할 때, 움직이기 전에 세는 초
KO = {"stator": "고정자", "hub": "올덤 디스크", "motor": "스텝모터", "eraser": "칠판지우개"}
KIND = {"stator": "st", "hub": "di", "eraser": "di"}  # 화면 그림. di는 180° 돌려도 같은 모양

# pick_align.py가 묻는 말 → (종류, 화면에 보일 말). 앞에서부터 맞는 것을 쓴다
ASKS = (
    ("고친 뒤 Enter", "fix", "집을 수 있는 부품이 없어요"),
    ("맞으면 손을 빼고 y", "height", "로봇이 부품 위에서 멈췄어요. 손끝이 부품보다 높고, 손가락 방향이 사진의 노란 네모와 같은지 보세요"),
    ("사진이 맞고", "ready", "사진의 노란 네모가 손가락 자리예요. 맞으면 「집기」를 눌러 주세요"),
    ("작업대에 손이 없으면", "again", "이어서 할까요? 작업대에 손이 없는지 보세요"),
    ("끝났습니다", "next", "하나 끝났어요. 놓은 부품을 치우고 「다음 부품」을 눌러 주세요"),
)


class Screen:
    """화면과 로봇 작업이 함께 보는 것. 바꿀 때는 lock을 잡는다."""

    def __init__(self) -> None:
        self.lock = threading.Condition()
        self.camera_lock = threading.Lock()  # 카메라는 한 번에 한 곳에서만 쓴다
        self.camera = None                   # 실제 카메라. 연결 전이나 끊은 뒤에는 None
        self.eye = self.refs = self.live_frame = None
        self.phase, self.ask, self.answer = "off", None, None
        self.ask_id = self.live_id = self.photo_id = 0
        self.stopping = self.auto_next = False
        self.step, self.lines, self.why = "", [], ""
        self.part, self.now, self.results = None, None, []
        self.marks: list[dict] = []
        self.spots: list[tuple] = []         # 바로 앞 사진에 있던 물건들의 자리
        self.still = 0                       # 부품이 있고, 놓을 자리가 비었고, 아무것도 안 움직인 사진이 몇 장 이어졌나
        self.note = ""
        self.jpeg = {}
        self.t0 = 0.0
        self.thread: threading.Thread | None = None

    # ---------- 화면에 보내는 것 ----------

    def state(self) -> dict:
        with self.lock:
            return {"real": REAL, "phase": self.phase, "ask": self.ask, "stopping": self.stopping, "auto": self.auto_next, "step": self.step, "lines": self.lines[-8:],
                    "why": self.why, "note": self.note, "part": self.part, "results": self.results, "photo": self.photo_id, "has": sorted(self.jpeg), "odd": sum(not m["ok"] for m in self.marks)}

    def say(self, *words, **more) -> None:
        """pick_align.py의 print를 대신한다. 검은 창에도 그대로 나온다."""
        text = " ".join(map(str, words))
        builtins.print(*words, **more)
        with self.lock:
            self.lines += [q.strip() for q in text.splitlines() if q.strip()]
            del self.lines[:-60]
            found = re.match(r"\s*\d+\. (.+)", text)
            if found:
                self.step = found[1]
            if text.startswith("움직이지 않았습니다:"):
                self.why = text.split(":", 1)[1].strip()
        if found and not REAL:
            time.sleep(0.7)  # 연습은 순식간에 끝나므로 순서를 볼 수 있게 쉰다

    def put(self, name: str, image: np.ndarray) -> None:
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            with self.lock:
                self.jpeg[name] = data.tobytes()
                self.photo_id += 1

    def show_live(self, color: np.ndarray, marks: bool) -> None:
        """실시간 사진에 이름과 방향을 얹어 내보낸다."""
        out = color.copy()
        for m in self.marks if marks else ():
            bgr = (90, 200, 60) if m["ok"] else (60, 60, 230)
            cv2.circle(out, m["at"], 12, bgr, -1, cv2.LINE_AA)
            if m["ok"]:
                cv2.arrowedLine(out, m["at"], m["tip"], bgr, 6, cv2.LINE_AA, tipLength=0.25)
            self.label(out, m["text"], (m["at"][0], m["at"][1] + 95), bgr)
        ok, data = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if ok:
            with self.lock:
                self.live_frame, self.live_id = data.tobytes(), self.live_id + 1
                self.lock.notify_all()

    @staticmethod
    def label(image: np.ndarray, text: str, at: tuple[int, int], bgr: tuple) -> None:
        """한글을 쓴다. cv2에는 한글 글꼴이 없어 Pillow를 쓰고, 그것도 없으면 영어 이름만 쓴다."""
        try:
            from PIL import Image, ImageDraw, ImageFont
            font = next(ImageFont.truetype(f, 34) for f in ("malgunbd.ttf", "malgun.ttf", "NotoSansCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc") if Screen.has_font(ImageFont, f))
        except (ImportError, StopIteration):
            cv2.putText(image, text.encode("ascii", "ignore").decode(), (at[0] - 60, at[1]), cv2.FONT_HERSHEY_SIMPLEX, 1.0, bgr, 3, cv2.LINE_AA)
            return
        w, h = int(font.getlength(text)) + 28, 50
        x, y = int(np.clip(at[0] - w // 2, 0, max(0, image.shape[1] - w))), int(np.clip(at[1] - h // 2, 0, image.shape[0] - h))
        pic = Image.new("RGB", (w, h), (22, 32, 43))
        ImageDraw.Draw(pic).text((14, 4), text, font=font, fill=(255, 255, 255))
        cut = np.array(pic)[:, :, ::-1][: image.shape[0] - y, : image.shape[1] - x]
        image[y : y + cut.shape[0], x : x + cut.shape[1]] = cut
        cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), bgr, 3)

    @staticmethod
    def has_font(fonts, name: str) -> bool:
        try:
            fonts.truetype(name, 34)
            return True
        except OSError:
            return False

    def look(self, depth: np.ndarray) -> None:
        """사진 속 부품의 이름과 각도. 화면에만 쓰고 로봇 계산에는 쓰지 않는다."""
        marks, spots, clear = [], [], True
        try:
            for t in self.eye.find(depth):
                if np.median(t["h"]) > 150:  # 사진에 찍힌 그리퍼
                    continue
                spots.append((t["x"], t["y"]))
                clear = clear and np.hypot(t["px"] - P.PLACE_XY[0], t["py"] - P.PLACE_XY[1]).min() > P.OPEN_MM / 2 + P.JAW_T + 5
                at = self.eye.to_pixel(t["x"], t["y"], self.eye.table_z(t["x"], t["y"]) + 30)
                try:
                    part = P.look_auto(self.eye, t, self.refs)
                except (P.Stop, P.CannotMeasure):
                    marks.append({"ok": False, "at": at, "text": "잴 수 없음"})
                    continue
                a, z = math.radians(part["deg"]), self.eye.table_z(part["x"], part["y"]) + part["body"]
                marks.append({"ok": True, "at": self.eye.to_pixel(part["x"], part["y"], z), "tip": self.eye.to_pixel(part["x"] + 38 * math.cos(a), part["y"] + 38 * math.sin(a), z),
                              "text": f"{KO.get(part['name'], part['name'])} {P.shown(part['name'], part['deg']):.0f}°"})
        except P.CannotMeasure:
            clear = False
        with self.lock:
            same = len(spots) == len(self.spots) and all(min(math.dist(a, b) for b in self.spots) < STILL_MM for a in spots)
            self.still = self.still + 1 if same and clear and any(m["ok"] for m in marks) else 0
            self.marks, self.spots = marks, spots
            self.note = "" if clear else "놓은 부품을 치우면 이어서 해요"

    # ---------- 묻고 답하기 ----------

    def question(self, prompt: str = "") -> str:
        """pick_align.py의 input을 대신한다. 화면에서 버튼을 누를 때까지 기다린다."""
        kind, text = next(((k, t) for key, k, t in ASKS if key in prompt), ("again", prompt.strip()))
        if kind == "next":
            self.finish()
        if kind in ("next", "fix") and self.auto_next and self.go_on():
            return ""
        with self.lock:
            if kind == "again" and not self.stopping or kind == "ready" and self.auto_next and not self.stopping:
                return ""  # 이 부품을 시작할 때 손을 뺀 것을 확인했다. 끝날 때까지 이어서 한다
            self.stopping = False
            self.ask_id += 1
            self.ask, self.answer = {"id": self.ask_id, "kind": kind, "text": text}, None
            self.phase = "ask"
            while self.answer is None:
                self.lock.wait()
            yes = self.answer == "yes"
            self.ask, self.phase, self.step, self.why = None, "run", "", ""
            if kind in ("ready", "next", "fix"):
                self.t0 = time.time()
        return ("y" if yes else "") if kind == "height" else ("" if yes else "q")

    def go_on(self) -> bool:
        """연속으로 할 때 다음 부품을 스스로 시작할 때까지 기다린다. 「정지」를 누르면 False.

        놓은 부품이 치워지고, 사진 두 장 사이에 아무것도 안 움직이면(손을 뺐으면) 3초를 센 뒤 시작한다. 세는 동안 무엇이든 움직이면 처음부터 다시 기다린다."""
        with self.lock:
            self.phase, self.still, self.spots, self.note, self.step = "wait", 0, [], "", ""
        left = COUNT_S
        while True:
            time.sleep(1 if left < COUNT_S or not REAL else 0.3)
            with self.lock:
                if self.stopping or not self.auto_next:
                    self.note = ""
                    return False
                if REAL and not self.still:
                    left = COUNT_S
                    self.note = self.note if "치우면" in self.note else "부품을 놓고 손을 빼면 이어서 해요" + (f" ({self.why.split(' 겹쳐')[0][:60]})" if self.why else "")
                    continue
                if left <= 0:
                    self.phase, self.note, self.why, self.t0 = "run", "", "", time.time()
                    return True
                self.note = f"{left}초 뒤에 움직여요. 손을 넣지 마세요"
            beep()
            left -= 1

    def reply(self, body: dict) -> dict:
        with self.lock:
            if not self.ask or body.get("id") != self.ask["id"] or body.get("answer") not in ("yes", "no"):
                return {"ok": False}  # 두 번 눌렀거나 지난 질문이다
            if body["answer"] == "yes" and self.ask["kind"] in ("ready", "height", "again", "next") and body.get("safe") is not True:
                return {"ok": False}
            self.auto_next = body.get("auto") is True
            self.answer = body["answer"]
            self.lock.notify_all()
        return {"ok": True}

    # ---------- 결과 ----------

    def finish(self) -> None:
        """부품 하나가 끝나면 한 줄 남긴다. 관리자 화면이 이 기록을 보여 준다."""
        with self.lock:
            now, self.now = self.now, None
            if not now or not now["checks"]:
                return
            last, name = now["checks"][-1], now["name"]
            errs = [abs(c["error"]) for c in now["checks"] if not c["why"]]
            good = not last["why"] and abs(last["error"]) <= P.OK_DEG
            self.results.append({"id": int(time.time() * 1000), "result": "ok" if good else "bad", "sec": max(1, round(time.time() - self.t0)), "kind": KIND.get(name, "nw"), "name": KO.get(name, name),
                                 "score": round(1 - now["cost"], 2), "a": round(P.shown(name, now["deg"]), 1), "target": round(P.shown(name, P.TARGET_DEG[name]), 1), "tol": P.OK_DEG, "errs": [round(e, 1) for e in errs] or [0], "signed": None if last["why"] else round(last["error"], 1),
                                 "tries": len(now["checks"]) - 1, "turn": round(now["turn"], 1), "mm": last.get("mm"), "why": last["why"], "real": REAL, "before": now["before"], "after": now["after"]})

    # ---------- 로봇 작업 ----------

    def start(self, body: dict) -> dict:
        with self.lock:
            if body.get("auto") is True and body.get("safe") is not True:
                return {"ok": False}  # 연속으로 하면 연결하자마자 움직이므로 손을 뺐는지 먼저 확인받는다
            if self.thread and self.thread.is_alive():
                return {"ok": False}
            self.auto_next = body.get("auto") is True
            self.phase, self.why, self.step, self.lines, self.stopping, self.now, self.part = "run", "", "연결하는 중", [], False, None, None
            self.thread = threading.Thread(target=self.work, daemon=True)
            self.thread.start()
        return {"ok": True}

    def work(self) -> None:
        sys.argv = ["pick_align.py", "auto", "check"] + (["real"] if REAL else [])
        why = ""
        try:
            while True:
                P.main()
                if REAL:
                    break
                if self.question("끝났습니다") == "q":
                    break
        except SystemExit as e:
            why = str(e.code) if isinstance(e.code, str) else next((q.split(":", 1)[1].strip() for q in reversed(self.lines) if q.startswith("멈춤:")), "멈췄습니다.")
        except Exception as e:  # noqa: BLE001 화면이 멈춘 채 남지 않게 이유를 보여 준다
            why = f"프로그램 오류: {e}"
            import traceback
            traceback.print_exc()
        with self.lock:
            self.phase, self.ask, self.why, self.step, self.marks = "off", None, why, "", []

    def watch(self) -> None:
        """실시간 화면. 로봇이 움직이는 동안에도 카메라가 보는 것을 보낸다."""
        looked, frame = 0.0, None
        while True:
            time.sleep(0.05)
            with self.lock:
                camera, waiting = self.camera, self.phase == "wait" or self.phase == "ask" and self.ask and self.ask["kind"] != "height"
            if camera is None:
                time.sleep(0.2)
                continue
            try:
                measure = waiting and time.time() - looked > LOOK_EVERY_S
                shot = color = None
                with self.camera_lock:
                    if self.camera is None:
                        continue
                    if measure:
                        shot = self.scene.capture(camera)
                    else:
                        if frame is None:
                            from mecheye.area_scan_3d_camera import Frame2D
                            frame = Frame2D()
                        if camera.capture_2d(frame).is_ok():
                            color = np.array(frame.get_color_image().data())
                if shot is not None:
                    color = shot[0]
                    self.look(shot[1])
                if measure:
                    looked = time.time()
                if color is not None:
                    self.show_live(color, bool(waiting))
            except Exception as e:  # noqa: BLE001 실시간 화면이 안 되어도 로봇 작업은 이어 간다
                builtins.print("실시간 화면:", e)
                time.sleep(2)


def beep() -> None:
    """움직이기 전에 소리로 알린다. 윈도우에서만 난다."""
    try:
        import winsound
        winsound.Beep(1200, 150)
    except (ImportError, RuntimeError):
        pass


S = Screen()


class NoPopup:
    """사진 창이 따로 뜨지 않게 os.startfile만 없는 것처럼 보이게 한다."""

    def __getattr__(self, name):
        if name == "startfile":
            raise AttributeError(name)
        return getattr(os, name)


class CameraGuard:
    """pick_align.py가 쓰는 카메라. 끊을 때 실시간 화면과 겹치지 않게 한다."""

    def __init__(self, camera) -> None:
        self.camera = camera

    def disconnect(self) -> None:
        with S.camera_lock:
            S.camera = None
            self.camera.disconnect()


class SceneGuard:
    def __init__(self, scene) -> None:
        self.scene = scene

    def capture(self, guard):
        S.step = "사진 찍고 각도 재기"
        with S.camera_lock:
            shot = self.scene.capture(guard.camera)
        if shot is not None:
            S.show_live(shot[0], False)
        return shot


class KeepWorld(sim.World):
    """연습 작업대. 한 번 돌 때마다 새로 채우지 않고, 놓은 부품만 치우며 다 쓰면 다시 채운다."""

    left: list = []

    def shoot(self):
        if not getattr(self, "ready", False):
            self.ready = True
            self.items = [o for o in KeepWorld.left if math.dist((o["x"], o["y"]), P.PLACE_XY) > 40] or self.items
        KeepWorld.left, S.step = self.items, "사진 찍고 각도 재기"
        shot = super().shoot()
        S.look(shot[1])
        S.show_live(shot[0], True)
        return shot

    def release(self, tip):
        super().release(tip)
        S.show_live(super().shoot()[0], False)


def connect_hooks() -> None:
    """pick_align.py는 고치지 않고, 묻고 말하고 저장하는 자리만 화면으로 잇는다. 움직임과 검사는 그대로다."""
    P.input, P.print, P.os = S.question, S.say, NoPopup()
    P.robot_io.print = P.gripper_io.print = S.say
    S.refs = anypart.load_refs()
    make_eye, open_camera, save_photo, save_check = P.Eye, P.open_camera, P.save_photo, P.save_check

    def eye(*a):
        S.eye = make_eye(*a)
        return S.eye

    def camera():
        scene, cam = open_camera()
        S.scene, S.camera = scene, cam
        return SceneGuard(scene), CameraGuard(cam)

    def photo(color, eye_, part, job):
        path = save_photo(color, eye_, part, job)
        drawn = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        S.put("pick", drawn)
        before = keep(drawn, "before")
        with S.lock:
            S.part = {"name": KO.get(part["name"], part["name"]), "deg": round(P.shown(part["name"], part["deg"]), 1), "turn": round(job["turn"], 1), "target": round(P.shown(part["name"], P.TARGET_DEG[part["name"]]), 1), "error": None, "mm": None, "why": ""}
            S.now = {"name": part["name"], "deg": part["deg"], "turn": job["turn"], "cost": part.get("table", {}).get(part["name"], 0.0), "checks": [], "before": before, "after": ""}
            if not REAL:
                S.t0 = time.time()
        return path

    def check(name, real, part, job, found):
        save_check(name, real, part, job, found)
        placed = cv2.imdecode(np.fromfile(HERE / "captures" / "placed.png", np.uint8), cv2.IMREAD_COLOR)
        S.put("placed", placed)
        with S.lock:
            if S.now:
                S.now["checks"].append(found)
                S.now["after"] = keep(placed, "after")
            if S.part:
                S.part |= {"error": found.get("error"), "mm": found.get("mm"), "why": found["why"]}

    P.Eye, P.open_camera, P.save_photo, P.save_check = eye, camera, photo, check
    sim.World = P.sim.World = KeepWorld


def keep(image: np.ndarray, when: str) -> str:
    """관리자 화면에서 볼 작은 사진."""
    folder = HERE / "captures" / "screen"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{datetime.now():%m%d_%H%M%S_%f}_{when}.jpg"
    cv2.imencode(".jpg", cv2.resize(image, (960, 768), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tofile(folder / name)
    return name


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def send(self, code: int, kind: str, data: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def answer(self, value: dict, code: int = 200) -> None:
        self.send(code, "application/json; charset=utf-8", json.dumps(value, ensure_ascii=False).encode())

    def local(self) -> bool:
        """이 노트북에서 연 이 화면의 요청만 받는다. 다른 웹페이지가 로봇을 움직이지 못하게 한다."""
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return host in (f"127.0.0.1:{PORT}", f"localhost:{PORT}") and origin in (None, f"http://{host}")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if not self.local():
            return self.answer({"ok": False}, 403)
        if path == "/":
            return self.send(200, "text/html; charset=utf-8", (HERE / "screen.html").read_bytes())
        if path == "/api/state":
            return self.answer(S.state())
        if path == "/live":
            return self.live()
        if path in ("/photo/pick", "/photo/placed") and path[7:] in S.jpeg:
            return self.send(200, "image/jpeg", S.jpeg[path[7:]])
        if re.fullmatch(r"/kept/[0-9_a-z]+\.jpg", path) and (HERE / "captures" / "screen" / path[6:]).exists():
            return self.send(200, "image/jpeg", (HERE / "captures" / "screen" / path[6:]).read_bytes())
        self.answer({"ok": False}, 404)

    def live(self) -> None:
        """사진을 이어 보내는 스트림(MJPEG). <img>에 그대로 넣으면 영상처럼 보인다."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        seen = 0
        try:
            while True:
                with S.lock:
                    S.lock.wait_for(lambda: S.live_id != seen, timeout=5)
                    seen, data = S.live_id, S.live_frame
                if data:
                    self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                else:
                    time.sleep(0.3)
        except OSError:
            pass  # 화면을 닫았다

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length < 10000 else b""
        if not self.local() or not self.headers.get("Content-Type", "").startswith("application/json"):
            return self.answer({"ok": False}, 403)
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return self.answer({"ok": False}, 400)
        if self.path == "/api/start":
            return self.answer(S.start(body))
        if self.path == "/api/answer":
            return self.answer(S.reply(body))
        if self.path == "/api/stop":
            with S.lock:
                S.stopping, S.auto_next = S.phase in ("run", "wait"), False
            return self.answer({"ok": True})
        self.answer({"ok": False}, 404)


def main() -> None:
    if sys.argv[1:] not in ([], ["real"]):
        raise SystemExit(__doc__)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    connect_hooks()
    threading.Thread(target=S.watch, daemon=True).start()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        raise SystemExit(f"이미 켜져 있습니다. 브라우저에서 http://127.0.0.1:{PORT} 을 여세요.") from None
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{PORT}"
    builtins.print(f"{'실제 장비' if REAL else '연습'} 화면: {url}\n끌 때는 이 창에서 Ctrl+C를 누르세요.")
    webbrowser.open(url)
    while True:
        try:
            time.sleep(1)
        except KeyboardInterrupt:
            with S.lock:
                moving = S.phase in ("run", "wait")
                if S.ask:
                    S.answer = "no"
                    S.lock.notify_all()
            if moving:
                builtins.print("\n로봇이 일하는 중입니다. 화면에서 「정지」를 누르고 멈춘 뒤 다시 Ctrl+C를 누르세요. 급하면 비상정지를 누르세요.")
                continue
            if S.thread:
                S.thread.join(60)  # 로봇, 그리퍼, 카메라를 끊는다
            break


if __name__ == "__main__":
    main()
