"""작업 화면 서버. 브라우저 화면에 카메라를 실시간으로 보여 주고, 화면의 버튼으로 pick_align.py를 돌린다.

실행: python screen.py          연습. 가짜 부품 세 개로 화면을 본다. 카메라와 로봇이 없어도 된다
      python screen.py real     실제 카메라와 로봇
브라우저에 http://127.0.0.1:8770 (연습은 8771)이 열린다. 이 노트북에서만 열린다. 끌 때는 이 창에서 Ctrl+C.

집는 방법은 python pick_align.py auto real check와 똑같다. 그 코드를 그대로 부르고, Enter를 누르던 것만 화면 버튼으로 바꿨다.
「정지」를 누르면 지금 가던 토막(2초 안팎)만 끝내고 서서 묻는다. 안전 정지가 아니므로 급하면 펜던트 비상정지를 누른다.
"""

import builtins
import copy
import json
import math
import os
import re
import signal
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

import anypart
import basket
import pick_align as P
import sim

HERE = Path(__file__).resolve().parent
REAL = sys.argv[1:] == ["real"]
PORT = 8770 if REAL else 8771  # 주소가 달라 연습 기록과 실제 기록이 섞이지 않는다
QUIET_S = 1.0                  # 화면이 이만큼 가만히 있으면 3D로 한 번 찍어 잰다. 3D는 번쩍이고 느려서 무언가 바뀌었을 때만 찍는다
LOOK_AGAIN_S = 6.0             # 화면이 계속 흔들려도 이 간격으로는 잰다
STILL_MM = 4.0                 # 연속으로 할 때, 물건들이 이보다 덜 움직였으면 손을 다 뺀 것으로 본다
BELT_CLEARS = False            # 놓는 자리가 카메라에 안 보일 때, 컨베이어가 놓은 부품을 스스로 치우는가. False면 하나 놓을 때마다 사람이 치우고 눌러야 이어서 한다
COUNT_S = 3                    # 연속으로 할 때, 움직이기 전에 세는 초
LOG_MAX = 5000                 # 화면에서 볼 수 있는 로그 줄 수. 더 오래된 것은 파일에 있다
LOG_DIR = Path(__file__).resolve().parent / "captures" / "log"
# 로그 한 줄의 종류. 앞에서부터 맞는 것을 쓴다. 화면에서 색과 거르기에 쓴다
LOG_KINDS = (("bad", r"멈춤:|멈췄|움직이지 않았|재지 못|오류|실패|틀어져서|정지했|그만두|실시간 화면:"), ("part", r"^알아본 부품"), ("good", r"^확인:|^지금까지|목표와|세 손가락 가운데가"),
             ("move", r"^\d+\. |^홈"), ("press", r"^\[화면\]"))
KO = {"stator": "고정자", "hub": "올덤 디스크", "motor": "스텝모터", "eraser": "칠판지우개", "unknown": "모르는 물건"}
KIND = {"stator": "st", "hub": "di", "eraser": "di"}  # 화면 그림. di는 180° 돌려도 같은 모양

# pick_align.py가 묻는 말 → (종류, 화면에 보일 말). 앞에서부터 맞는 것을 쓴다
ASKS = (
    ("고친 뒤 Enter", "fix", "집을 수 있는 부품이 없어요"),
    ("정지했습니다", "pause", "멈췄어요. 이어서 하거나 그만할 수 있어요. 손을 빼고 누르세요"),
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
        self.thinking = False                # 각도를 계산하는 중. 실시간 촬영을 쉬어 계산이 느려지지 않게 한다
        self.quitting = False                # 검은 창에서 Ctrl+C를 눌렀다. 지금 동작까지 하고 끈다
        self.robot = False                   # 로봇 브리지가 이어져 있는가
        self.seen_at = 0.0                   # 카메라가 마지막으로 사진을 보낸 시각
        self.piled = False  # 안 보이는 놓는 자리에 부품이 있을 수 있다
        self.gray, self.moved_at, self.dirty = None, 0.0, True  # 바로 앞 작은 사진, 마지막으로 무언가 움직인 시각, 3D로 다시 재야 하는가
        self.step, self.lines, self.why = "", [], ""
        self.log: list[dict] = []            # 화면에 보여 줄 로그 전부. n은 번호, t는 시각, k는 종류, x는 글
        self.log_n = 0
        self.part, self.now, self.results = None, None, []
        self.marks: list[dict] = []
        self.spots: list[tuple] = []         # 바로 앞 사진에 있던 물건들의 자리
        self.still = 0                       # 부품이 있고, 놓을 자리가 비었고, 아무것도 안 움직인 사진이 몇 장 이어졌나
        self.note = ""
        self.jpeg = {}
        self.stuck = 0                       # 집을 게 없다고 한 것이 화면이 그대로인 채 몇 번 이어졌나
        self.t0 = 0.0
        self.thread: threading.Thread | None = None

    # ---------- 화면에 보내는 것 ----------

    def state(self) -> dict:
        with self.lock:
            links = {"robot": self.robot, "camera": self.camera is not None and (self.thinking or time.time() - self.seen_at < 8) if REAL else self.phase != "off", "gripper": self.robot}
            return {"real": REAL, "links": links, "phase": self.phase, "ask": self.ask, "stopping": self.stopping, "auto": self.auto_next, "step": self.step, "lines": self.lines[-8:],
                    "why": self.why, "note": self.note, "part": self.part, "results": self.results, "photo": self.photo_id, "has": sorted(self.jpeg), "odd": sum(not m["ok"] for m in self.marks)}

    def write(self, text: str, when: str = "") -> None:
        """로그에 더한다. 지난 로그를 읽을 때만 when을 준다. 실제 장비 로그는 captures/log에 날짜마다 한 파일로도 남긴다."""
        rows = [q.strip().replace(str(HERE) + os.sep, "") for q in text.splitlines() if q.strip()]
        now = datetime.now()
        with self.lock:
            for q in rows:
                kind = next((k for k, words in LOG_KINDS if re.search(words, q)), "etc")
                self.log_n += 1
                self.log.append({"n": self.log_n, "t": when or f"{now:%m-%d %H:%M:%S}", "k": kind, "x": q})
            del self.log[:-LOG_MAX]
            if REAL and not when and rows:
                LOG_DIR.mkdir(parents=True, exist_ok=True)
                with (LOG_DIR / f"{now:%Y-%m-%d}.txt").open("a", encoding="utf-8") as out:
                    out.writelines(f"{now:%H:%M:%S} {q}\n" for q in rows)

    def read_old(self) -> None:
        """프로그램을 껐다 켜도 지난 로그를 볼 수 있게, 최근 파일 7개를 읽어 온다."""
        for path in sorted(LOG_DIR.glob("????-??-??.txt"))[-7:] if REAL else ():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[-LOG_MAX:]:
                self.write(line[9:], f"{path.stem[5:]} {line[:8]}")

    def say(self, *words, **more) -> None:
        """pick_align.py의 print를 대신한다. 검은 창에도 그대로 나온다."""
        text = " ".join(map(str, words))
        builtins.print(*words, **more)
        self.write(text)
        with self.lock:
            self.lines += [q.strip() for q in text.splitlines() if q.strip()]
            del self.lines[:-60]
            found = re.match(r"\s*\d+\. (.+)", text)
            if found:
                self.step, self.thinking = found[1], False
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
            bgr = (90, 200, 60) if "tip" in m else (190, 70, 150) if m["ok"] else (60, 60, 230)
            if "tip" in m:
                cv2.arrowedLine(out, m["at"], m["tip"], bgr, 6, cv2.LINE_AA, tipLength=0.25)
            P.cross(out, m["at"], bgr)
            self.label(out, m["text"], (m["at"][0], m["at"][1] + (-95 if "tip" in m and m["tip"][1] > m["at"][1] + 40 else 95)), bgr)  # 화살표가 아래를 보면 이름을 위에 쓴다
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
                if np.median(t["h"]) > 150 or basket.holds(P.BASKET["box"], t):  # 사진에 찍힌 그리퍼, 바구니
                    continue
                spots.append((t["x"], t["y"]))
                clear = clear and not P.occupies(t, P.PLACE_XY)
                at = self.eye.to_pixel(t["x"], t["y"], self.eye.under(t["x"], t["y"]) + 30)
                try:
                    part = P.look_auto(self.eye, t, self.refs)
                except P.Hidden as e:
                    marks.append({"ok": True, "at": at, "text": f"{KO.get(e.args[1]['name'], e.args[1]['name'])} (앞이 가려짐)"})
                    continue
                except P.Unknown:
                    try:
                        P.unknown_part(t)
                        cx, cy = P.weight_center(t)
                        marks.append({"ok": True, "at": self.eye.to_pixel(cx, cy, self.eye.under(cx, cy) + P.heights(t["h"])[0]), "text": "모르는 물건 → 바구니"})
                    except P.Stop:
                        marks.append({"ok": False, "at": at, "text": "모르는 물건"})
                    continue
                except (P.Stop, P.CannotMeasure):
                    marks.append({"ok": False, "at": at, "text": "끝에 걸림, 가운데로" if t["edge"] else "잴 수 없음"})
                    continue
                a, z = math.radians(part["deg"]), self.eye.under(part["x"], part["y"]) + part["body"]
                marks.append({"ok": True, "at": self.eye.to_pixel(part["x"], part["y"], z), "tip": self.eye.to_pixel(part["x"] + 38 * math.cos(a), part["y"] + 38 * math.sin(a), z),
                              "text": f"{KO.get(part['name'], part['name'])} {P.shown(part['name'], part['deg']):.0f}°"})
        except P.CannotMeasure:
            clear = False
        with self.lock:
            same = len(spots) == len(self.spots) and all(min(math.dist(a, b) for b in self.spots) < STILL_MM for a in spots)
            quiet = time.time() - self.moved_at > QUIET_S
            self.still = 1 if (same or quiet) and clear and any(m["ok"] for m in marks) else 0
            self.marks, self.spots = marks, spots
            self.note = "" if clear else "놓은 부품을 치우면 이어서 해요"

    # ---------- 묻고 답하기 ----------

    def question(self, prompt: str = "") -> str:
        """pick_align.py의 input을 대신한다. 화면에서 버튼을 누를 때까지 기다린다."""
        self.thinking = False
        kind, text = next(((k, t) for key, k, t in ASKS if key in prompt), ("again", prompt.strip()))
        if kind == "next":
            self.finish()
        self.stuck = self.stuck + 1 if kind == "fix" else 0
        if self.quitting and kind != "height":
            return "q"
        if kind in ("next", "fix") and self.auto_next and (not self.piled or BELT_CLEARS) and self.go_on():
            return ""
        with self.lock:
            if kind == "again" and not self.stopping or kind == "ready" and self.auto_next and not self.stopping:
                return ""  # 이 부품을 시작할 때 손을 뺀 것을 확인했다. 끝날 때까지 이어서 한다
            self.stopping = False
            self.ask_id += 1
            self.ask, self.answer = {"id": self.ask_id, "kind": kind, "text": text}, None
            self.phase = "ask"
            while self.answer is None and not self.quitting:
                self.lock.wait()
            yes = self.answer == "yes"
            if yes and kind == "next":
                self.piled = False  # 치웠다고 확인받았다
            self.ask, self.phase, self.step, self.why = None, "run", "", ""
            if kind in ("ready", "next", "fix"):
                self.t0 = time.time() if kind == "ready" else 0.0
        return ("y" if yes else "") if kind == "height" else ("" if yes else "q")

    def go_on(self) -> bool:
        """연속으로 할 때 다음 부품을 스스로 시작할 때까지 기다린다. 「정지」를 누르면 False.

        놓은 부품이 치워지고, 사진 두 장 사이에 아무것도 안 움직이면(손을 뺐으면) 3초를 센 뒤 시작한다. 세는 동안 무엇이든 움직이면 처음부터 다시 기다린다."""
        with self.lock:
            self.phase, self.still, self.spots, self.note, self.step, self.dirty = "wait", 0, [], "", "", True
        left = COUNT_S
        while True:
            time.sleep(1 if left < COUNT_S or not REAL else 0.3)
            with self.lock:
                if self.stopping or not self.auto_next:
                    self.note = ""
                    return False
                if REAL and (not self.still or self.stuck >= 2):  # 두 번 봐도 집을 게 없으면 무언가 바뀔 때까지 다시 찍지 않는다
                    left = COUNT_S
                    self.note = self.note if "치우면" in self.note else ("집을 수 있는 게 없어요. 치우거나 옮겨 주세요" if self.stuck >= 2 else "부품을 놓고 손을 빼면 이어서 해요") + (f" ({self.why.split(' 겹쳐')[0][:60]})" if self.why else "")
                    continue
                if left <= 0:
                    self.phase, self.note, self.why, self.t0 = "run", "", "", 0.0
                    return True
                self.note = f"{left}초 뒤에 움직여요. 손을 넣지 마세요"
            beep()
            left -= 1

    def reply(self, body: dict) -> dict:
        with self.lock:
            if not self.ask or body.get("id") != self.ask["id"] or body.get("answer") not in ("yes", "no"):
                return {"ok": False}  # 두 번 눌렀거나 지난 질문이다
            if body["answer"] == "yes" and self.ask["kind"] in ("ready", "height", "again", "next", "pause") and body.get("safe") is not True:
                return {"ok": False}
            kind, name = self.ask["kind"], {"fix": "다시 찍기", "ready": "집기", "height": "맞아요, 집기", "again": "계속하기", "next": "다음 부품", "pause": "이어서 하기"}
            self.write(f"[화면] 「{name.get(kind, '예') if body['answer'] == 'yes' else {'height': '달라요', 'pause': '그만하기'}.get(kind, '연결 끊기')}」를 눌렀습니다")
            self.auto_next = body.get("auto") is True and body["answer"] == "yes"  # 그만두었으면 스스로 다음 것을 시작하지 않는다
            self.answer = body["answer"]
            self.lock.notify_all()
        return {"ok": True}

    # ---------- 결과 ----------

    def finish(self) -> None:
        """부품 하나가 끝나면 한 줄 남긴다. 관리자 화면이 이 기록을 보여 준다."""
        with self.lock:
            now, self.now, t0, self.t0 = self.now, None, self.t0, 0.0
            if now and now.get("odd"):  # 바구니로 치운 모르는 물건
                self.results.append({"id": int(time.time() * 1000), "result": "odd", "sec": max(1, round(time.time() - (t0 or time.time()))), "kind": "nw", "name": "모르는 물건", "score": round(1 - now["cost"], 2), "a": 0, "target": 0, "tol": P.OK_DEG,
                                     "errs": [0], "signed": None, "tries": 0, "turn": 0, "mm": None, "why": now["odd"], "real": REAL, "before": now["before"], "after": now["after"]})
                return
            if now and now.get("blind"):  # 놓은 자리가 안 보여 각도를 못 잰 것
                name = now["name"]
                self.results.append({"id": int(time.time() * 1000), "result": "bad" if now["blind"] == "못 집음" else "done", "sec": max(1, round(time.time() - (t0 or time.time()))), "kind": KIND.get(name, "nw"), "name": KO.get(name, name),
                                     "score": round(1 - now["cost"], 2), "a": round(P.shown(name, now["deg"]), 1), "target": round(P.shown(name, P.TARGET_DEG[name]), 1), "tol": P.OK_DEG, "errs": [0], "signed": None, "tries": 0,
                                     "turn": round(now["turn"], 1), "mm": None, "why": now["blind"], "real": REAL, "before": now["before"], "after": now["after"]})
                return
            if not now or not now["checks"]:
                return
            last, name = now["checks"][-1], now["name"]
            errs = [abs(c["error"]) for c in now["checks"] if not c["why"]]
            good = not last["why"] and abs(last["error"]) <= P.OK_DEG
            self.results.append({"id": int(time.time() * 1000), "result": "ok" if good else "bad", "sec": max(1, round(time.time() - (t0 or time.time()))), "kind": KIND.get(name, "nw"), "name": KO.get(name, name),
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
            self.write("[화면] 「연결하기」를 눌렀습니다")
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
            self.robot = self.thinking = self.stopping = False
            if why:
                self.write(why if why.startswith("멈") else f"멈춤: {why}")
            self.phase, self.ask, self.why, self.step, self.marks = "off", None, why, "", []

    def changed(self, color: np.ndarray) -> None:
        """2D 사진 두 장을 견줘 무언가 움직였는지 본다. 움직였으면 세던 것을 멈추고, 가만해지면 3D로 다시 재게 한다."""
        gray = cv2.GaussianBlur(cv2.resize(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), (160, 128), interpolation=cv2.INTER_AREA), (5, 5), 0).astype(np.float32)
        old, self.gray = self.gray, gray
        if old is None:
            return
        diff = gray - old
        if (np.abs(diff - np.median(diff)) > 10).mean() > 0.002:
            with self.lock:
                self.moved_at, self.dirty, self.still, self.stuck = time.time(), True, 0, 0

    def watch(self) -> None:
        """실시간 화면. 로봇이 움직이는 동안에도 카메라가 보는 것을 보낸다. 각도를 계산하는 동안에는 쉰다.

        기다릴 때도 2D로만 본다. 무언가 바뀌었다가 가만해졌을 때만 3D로 한 번 찍어 이름과 각도를 잰다."""
        looked, frame, waited = 0.0, None, False
        while True:
            time.sleep(0.05)
            with self.lock:
                camera, waiting = self.camera, self.phase == "wait" or self.phase == "ask" and self.ask and self.ask["kind"] not in ("height", "pause")
            if camera is None or self.thinking:
                time.sleep(0.2)
                continue
            try:
                if waiting and not waited:
                    self.gray, self.dirty = None, True
                waited, now = bool(waiting), time.time()
                measure = waiting and self.dirty and self.gray is not None and (now - self.moved_at > QUIET_S or now - looked > LOOK_AGAIN_S)
                shot = color = None
                with self.camera_lock:
                    if self.camera is None or self.thinking:
                        continue
                    if measure:
                        self.dirty = False
                        shot = self.scene.capture(camera)
                    else:
                        if frame is None:
                            from mecheye.area_scan_3d_camera import Frame2D
                            frame = Frame2D()
                        if camera.capture_2d(frame).is_ok():
                            color = np.array(frame.get_color_image().data())
                if shot is not None:
                    self.look(shot[1])
                    looked = time.time()
                elif measure:
                    self.dirty = True
                elif color is not None and waiting:
                    self.changed(color)
                if color is None and shot is not None:
                    color = shot[0]
                if color is not None:
                    self.seen_at = time.time()
                    self.show_live(color, bool(waiting))
                else:
                    self.still = 0  # 사진이 안 오면 움직이지 않는다
            except Exception as e:  # noqa: BLE001 실시간 화면이 안 되어도 로봇 작업은 이어 간다
                self.still = 0
                builtins.print("실시간 화면:", e)
                self.write(f"실시간 화면: {e}")
                time.sleep(2)


def beep() -> None:
    """움직이기 전에 소리로 알린다. 윈도우에서만 난다."""
    try:
        import winsound
        winsound.Beep(1200, 150)
    except (ImportError, RuntimeError):
        pass


S = Screen()
BOOT = int(time.time() * 1000)  # 프로그램을 새로 켰는지 화면이 알아보는 번호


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
            S.thinking = True
            S.t0 = S.t0 or time.time()
            shot = self.scene.capture(guard.camera)
        if shot is not None:
            S.seen_at = time.time()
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
    P.stop_asked = lambda: S.stopping or S.quitting
    connect = P.robot_io.connect

    def robot(*a, **k):
        got = connect(*a, **k)
        S.robot = True
        return got

    P.robot_io.connect = robot
    S.refs = anypart.load_refs()
    make_eye, open_camera, save_photo, save_check, save_basket = P.Eye, P.open_camera, P.save_photo, P.save_check, P.save_basket

    def eye(*a):
        got = make_eye(*a)
        S.eye = copy.copy(got)  # 사진마다 카메라 기울기를 새로 맞추므로 로봇 계산과 화면이 같은 것을 함께 쓰면 안 된다
        return got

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

    def basketed(shot, *a):
        result = save_basket(shot, *a)
        if shot is not None:
            S.put("placed", shot[0])
        with S.lock:
            if S.now and result == "바구니에 넣음":
                S.now["odd"] = result
            if S.part:
                S.part["why"] = result
        return result

    save_unseen = P.save_unseen

    def unseen(shot, *a):
        result = save_unseen(shot, *a)
        if shot is not None:
            S.put("placed", shot[0])
        with S.lock:
            S.piled = not result  # 놓은 부품이 그 자리에 있다. 안 보이므로 치웠는지 사람에게 묻는다
            if S.now:
                S.now["blind"] = result or "각도 안 잼"
                S.now["after"] = keep(shot[0], "after") if shot is not None else ""
            if S.part:
                S.part["why"] = result or "카메라 밖에 놓아서 각도는 안 쟀어요"
        return result

    P.save_basket, P.save_unseen = basketed, unseen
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
        if path == "/api/log":
            after = parse_qs(urlparse(self.path).query).get("after", ["0"])[0]
            after = int(after) if after.isdigit() else 0
            with S.lock:
                return self.answer({"boot": BOOT, "last": S.log_n, "rows": [q for q in S.log if q["n"] > after]})
        if path == "/live.jpg":
            return self.live()
        if path in ("/photo/pick", "/photo/placed") and path[7:] in S.jpeg:
            return self.send(200, "image/jpeg", S.jpeg[path[7:]])
        if re.fullmatch(r"/kept/[0-9_a-z]+\.jpg", path) and (HERE / "captures" / "screen" / path[6:]).exists():
            return self.send(200, "image/jpeg", (HERE / "captures" / "screen" / path[6:]).read_bytes())
        self.answer({"ok": False}, 404)

    def live(self) -> None:
        """실시간 사진 한 장. after와 같은 장이면 새 사진을 1초까지 기다린다. 영상처럼 이어 보내면 탭마다 연결을 하나씩 붙잡아 화면이 멎었다(12/30)."""
        after = parse_qs(urlparse(self.path).query).get("after", ["0"])[0]
        with S.lock:
            S.lock.wait_for(lambda: str(S.live_id) != after, timeout=1)
            n, data = S.live_id, S.live_frame
        if not data or str(n) == after:
            self.send_response(204)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        self.send_response(200)
        for k, v in (("Content-Type", "image/jpeg"), ("Cache-Control", "no-store"), ("X-Frame", str(n)), ("Content-Length", str(len(data)))):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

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
            S.write("[화면] 「정지」를 눌렀습니다")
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
    S.read_old()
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
                S.quitting = True
                busy = S.thread is not None and S.thread.is_alive()
                S.lock.notify_all()
            if busy:
                builtins.print("\n끄는 중입니다. 가던 동작만 끝내고, 들고 있는 부품이 있으면 내려놓고 홈으로 간 뒤 꺼집니다. 급하면 비상정지를 누르세요. 바로 끄려면 Ctrl+C를 한 번 더 누르세요.")
                try:
                    while S.thread.is_alive():  # 로봇, 그리퍼, 카메라를 끊는다
                        S.thread.join(0.5)
                except KeyboardInterrupt:
                    builtins.print("\n기다리지 않고 바로 끕니다. 로봇은 보낸 토막까지는 갑니다.")
            builtins.print("껐습니다.")
            sys.stdout.flush()
            # 카메라 SDK가 끝내기를 붙잡아 「껐습니다」 뒤에도 창이 안 돌아왔다(12/30). os._exit도 윈도우에서는 SDK의 마무리를 기다리므로 스스로를 강제로 끝낸다
            os.kill(os.getpid(), signal.SIGTERM if os.name == "nt" else signal.SIGKILL)


if __name__ == "__main__":
    main()
