"""시연 앱 「여러 부품 정렬」의 촬영과 로봇 이동 — 각도 계산은 tray_angle.py가 한다.

  shoot   촬영 대기 자세에서 한 장 찍어 부품을 모두 찾고, 등록한 특이점이 있으면 바로 잰다. 로봇은 움직이지 않는다
  pick    사진에서 누른 면을 특이점으로 등록하고 같은 사진의 부품을 모두 잰다
  plan    잰 부품을 집어 돌려 놓는 경로를 만들고 검사한다. 로봇은 움직이지 않는다
  run     **로봇이 움직인다.** 잰 부품을 먼저 모두 놓는 위치로 옮기고, 못 잰 부품은 하나씩 카메라를 수직 위로 옮겨 다시 찍은 뒤 재어지면 옮긴다. 부품을 놓을 때마다 카메라를 그 부품 바로 위로 옮겨 다시 찍어 놓인 각도를 확인하고, 못 잰 것만 촬영 대기 자세에서 한 번 더 찍는다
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
import contextlib
import csv
import dataclasses
import json
import math
import re
import secrets
import time
from datetime import datetime

import cv2
import numpy as np

import angle_check
import grip_touch
import pick_engine
import tray_angle

TOP_LIMIT_Z_MM = -10.0  # 부품 윗면이 이보다 높으면 카메라를 옮기지 않는다(옮길 때 손가락 끝 Z 40과 50 mm 차이. pick_engine의 규칙과 같다)
SPOT_STEP_MM = 20.0  # 카메라를 세울 자리를 이 간격으로 찾는다
VIEW_U, VIEW_V = (150, 1130), (230, 560)  # 다시 찍을 때 부품이 들어와야 할 픽셀 범위. 더 아래는 그리퍼와 그 그림자다
MOVED_MM = 10.0  # 다시 찍은 자리가 처음과 이보다 다르면 부품이 움직였거나 카메라 자리가 틀린 것이라 집지 않는다
TURN_MAX_DEG = 170.0  # 집어서 놓을 때까지 손목이 도는 한도. 180°를 넘으면 로봇이 반대로 돌 수 있다
TIP_MIN_MM = 10.0  # 손가락 끝을 작업대에서 이만큼은 띄운다. 12/29 실제 사진에서 깔아 둔 종이가 5.5 mm 들떠 있었다
HOLD_MIN_MM = 5.0  # 손가락 끝이 부품 윗면보다 적어도 이만큼 아래로 내려가야 집는다
FINGER_MM = 296.0  # 플랜지에서 손가락 끝까지(12/29 실제 장비, code/pick_align.py와 같은 값). robot.json의 tool_offset_mm은 펜던트 TCP가 바뀌면 틀려져 실제 장비에서는 이 값으로 다시 구한다
GRIPPER_DOS = (1, 0, 2, 3)  # 그리퍼 입력 1~4에 물린 DO. 0과 1이 서로 바뀌어 물려 있다(12/29 확인, code/pick_align.py와 같은 값). gripper_io.py의 값 대신 쓴다
CLOSE_WAIT_S = 6.0  # 닫기 신호 뒤 들기까지. 파지 5~7번은 속도가 느려 2초로는 덜 물린 채 든다
SETTLE_MM = 1.0  # 놓을 때 집은 높이보다 이만큼 위에서 놓는다(작업대에 누르지 않게)
# 놓는 위치 2×3칸. x, y는 첫 칸, step은 칸 간격, dz는 부품을 찍은 작업대보다 얼마나 높은지,
# preset은 JRT 파지 번호(고정자 5, 올덤 6, 스텝모터 7), tip은 집을 때 작업대에서 손가락 끝까지의 높이, count는 놓을 칸 수(1이면 한 개만 옮기는 시험)다.
# 기본 자리는 촬영 대기 자세의 사진에 보여서, 놓은 뒤 다시 찍으면 놓인 각도를 잴 수 있다. 실제 작업대에서 비어 있는지는 확인하지 않았다
PLACE = {"count": 1, "x": 300.0, "y": -20.0, "step": 100.0, "dz": 0.0, "preset": 6, "tip": 0.0}
PLACE_RANGE = {"count": (1, 6), "x": (100, 450), "y": (-350, 400), "step": (100, 150), "dz": (-10, 60), "preset": (1, 10), "tip": (0, 60)}
PLACE_LABEL = {"count": "칸 수", "x": "1번 칸 X", "y": "1번 칸 Y", "step": "칸 간격", "dz": "높이 차이", "preset": "파지 번호", "tip": "손끝 높이 (0이면 자동)"}
STEP_NAMES = ("부품 위로 이동", "집는 높이로 내려가기", "들어 올리기", "놓을 자리 위로 이동하며 회전", "놓는 높이로 내려가기", "위로 올라가기")  # 경유점 1~6
SAME_PART_MM = 25.0  # 다시 찍은 사진에서 이 거리 안의 것을 같은 부품으로 본다
FAKE_TABLE_Z = -119.0  # 연습 사진의 작업대 높이(12/28 실제 사진에서 잰 값)
CLOUD_STEP = 2  # 3D 화면에는 가로세로 이 간격의 픽셀만 보낸다
# 놓을 자리의 중심이 들어가야 하는 직사각형(사진 좌표 X, Y mm). 손목을 -150~150° 어디로 돌려도 팔이 닿고 robot.json의 작업 범위 안인 곳이다(HCR-3A 모델로 계산). 로봇이나 카메라를 다시 보정하면 다시 정한다
WORK_AREA = ((160.0, 420.0), (-260.0, 60.0))
# 부품을 찾는 영역(사진 좌표 mm)은 이 직사각형에서 놓을 칸 둘레를 뺀 것이다(Tray._pick_area). 12/28·12/30 실제 깊이 사진에서 빈 곳 없이 찍힌 범위이고, Y 아래 끝은 WORK_AREA에 맞췄다
SEEN_AREA = ((210.0, 390.0), (-260.0, 60.0))
SLOT_CLEAR_MM = 80.0  # 칸 가운데에서 영역까지. 반지름 20 mm인 부품이 영역 안에 다 들어오면 칸과 100 mm(PLACE_RANGE의 step) 떨어진다
PICK_MIN_MM = 60.0  # 칸을 빼고 남은 변이 이보다 짧으면 쓰지 않는다. 한 칸이면 어디에 두어도 80 mm는 남으므로 칸이 영역에 들어가지 않는다
NAME = re.compile(r"[0-9A-Za-z가-힣_-]{1,30}")


class Tray:
    def __init__(self, app) -> None:
        self.app, self.main_dir = app, app.root / "main"
        self.reg: dict | None = None
        self.name = ""  # 저장했거나 불러온 등록 이름
        self.scene: dict | None = None
        self.color = None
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
        self.spots: list[tuple] | None = None  # 팔이 닿는 [(손가락 끝 x, y, 그때의 카메라 → 베이스)]

    # ---------- 화면에 주는 값 ----------

    def state(self, _body: dict | None = None) -> dict:
        reg = self.reg and {n: float(self.reg[n]) for n in tray_angle.FEATURE} | {"tilt": self.reg.get("tilt"), "edge": self.reg.get("edge"), "photo": self.reg["photo"], "photo_old": self.reg.get("photo_old", False)}
        return {
            "ok": True, "real": self.app.real, "show_deg": tray_angle.SHOW_DEG, "name": self.name, "names": sorted(f.stem for f in (self.main_dir / "parts").glob("*.json")), "reg": reg,
            "photo": self.scene is not None, "area": [[x, y] for x, y in zip(WORK_AREA[0] + WORK_AREA[0][::-1], np.repeat(WORK_AREA[1], 2).tolist())], "pick_area": self._pick_area(), "flat": self.scene["flat"] if self.scene else None, "results": self.results, "steps": self.steps, "after": self.after, "running": self.running, "busy": self.app.lock.locked(), "place": self._place(), "place_labels": PLACE_LABEL, "place_ranges": PLACE_RANGE, "used": self._used(), "fakes": list(tray_angle.FAKE_FACE),
        }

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
        shots = [self.main_dir / "captures" / n for n in ("look_color.png", "look_depth.tiff")]
        why = self.app.run_all.run_stage(self.main_dir, ["look_shot.py"], shots)
        if why:
            raise SystemExit(why)
        color, depth = (cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_UNCHANGED) for f in shots)  # 한글 경로도 읽는다
        if color is None or depth is None:
            raise SystemExit("찍은 사진을 읽지 못했습니다.")
        return color, depth

    def _result(self, reg: dict, part: dict, over: bool) -> dict:
        out = tray_angle.measure(reg, part) | {"over": over}
        if self.poses and "fake_off" in reg:  # 연습: 실제 방향을 알고 있다
            pose = min(self.poses, key=lambda q: math.dist(q[:2], part["mid"]))
            out["true"] = tray_angle.wrap(pose[2] + reg["fake_off"], reg["period"])
            out["err"] = None if out["deg"] is None else abs(tray_angle.wrap(out["deg"] - out["true"], reg["period"]))
        return out

    def _pick_area(self) -> list[list[float]]:
        """부품을 찾는 직사각형 [[x 최소, x 최대], [y 최소, y 최대]]. SEEN_AREA에서 놓을 칸 둘레를 빼고 남은 가장 큰 것이다."""
        (x0, x1), (y0, y1) = SEEN_AREA
        place = self._place()
        xs, ys = zip(*(self._slot_xy(place, n) for n in range(place["count"])))
        left, right, low, high = min(xs) - SLOT_CLEAR_MM, max(xs) + SLOT_CLEAR_MM, min(ys) - SLOT_CLEAR_MM, max(ys) + SLOT_CLEAR_MM
        rest = [((x0, min(x1, left)), (y0, y1)), ((max(x0, right), x1), (y0, y1)), ((x0, x1), (y0, min(y1, low))), ((x0, x1), (max(y0, high), y1))]
        rest = [q for q in rest if all(b - a >= PICK_MIN_MM for a, b in q)]
        # 여섯 칸처럼 칸을 빼면 자리가 남지 않을 때는 빼지 않는다. 부품이 칸과 너무 가까우면 _check_slots가 막는다
        return [list(q) for q in max(rest, key=lambda q: (q[0][1] - q[0][0]) * (q[1][1] - q[1][0]), default=SEEN_AREA)]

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
        cv2.polylines(image, [np.array([tray_angle.to_pixel(self.scene, x, y, 0.0) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])], True, (0, 230, 255), 3, cv2.LINE_AA)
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

    def _measure_all(self) -> None:
        if self.gone:
            raise SystemExit("이미 옮긴 부품이 있는 사진입니다. 다시 찍으세요.")
        self.job = {}
        self.steps = [s for s in self.steps if s["name"] in ("촬영", "부품 찾기")]
        with self._step("각도 계산", run=False):
            self.results = [self._result(self.reg, part, False) for part in self.scene["parts"]] if self.reg else []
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
                self.poses = self.poses[2:3]  # 여섯 개를 두면 사진 안에 놓을 자리가 남지 않는다
        k, t = self.app._camera()
        with self._step("촬영", run=False):
            self.color, depth = self._photo(t)
        with self._step("부품 찾기", run=False):
            scene = tray_angle.find_parts(depth, k, t)
            area = self._pick_area()
            mine = self._inside(np.array([q["mid"] for q in scene["parts"]]), area)
            if not mine.any():
                raise SystemExit("부품 놓는 영역 안에 부품이 없습니다. 그림의 노란 직사각형 안에 부품을 두고 다시 찍으세요.")
            # 영역 밖의 것은 재지도 옮기지도 않지만, 그리퍼가 부딪히지 않는지 볼 때는 그대로 둔다
            scene |= {"area": area, "away": [q for q, ok in zip(scene["parts"], mine) if not ok], "parts": [q for q, ok in zip(scene["parts"], mine) if ok]}
            self.scene = scene
        flat, self.scene["flat"] = tray_angle.from_above(self.color, k, t, self.scene["table_z"])
        path = self.app.image_path("tray_map")
        path.parent.mkdir(exist_ok=True)
        cv2.imencode(".png", flat)[1].tofile(path)
        self._measure_all()
        return self.state()

    # ---------- 특이점 등록 ----------

    def pick(self, body: dict) -> dict:
        u, v = body.get("u"), body.get("v")
        if self.scene is None:
            raise SystemExit("먼저 사진을 찍으세요.")
        if any(isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a) for a in (u, v)):
            raise SystemExit("누른 자리를 읽지 못했습니다.")
        try:
            part, cell = tray_angle.pick(self.scene, u, v, 20 if body.get("edge") is True else 8)  # 선은 부품 바로 바깥을 눌러도 된다
            reg = (tray_angle.register_edge if body.get("edge") is True else tray_angle.register_slope if body.get("slope") is True else tray_angle.register)(part, *cell)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        if self.poses:
            reg["fake_off"] = reg["dir"] - min(self.poses, key=lambda q: math.dist(q[:2], part["mid"]))[2]
        reg["photo"] = self._jpeg(tray_angle.snapshot(self.color, self.scene, part, reg))
        self.reg, self.name, self.picked = reg, "", (part, reg)
        self._measure_all()
        return self.state()

    @staticmethod
    def _jpeg(image: np.ndarray) -> str:
        return base64.b64encode(cv2.imencode(".jpg", image)[1].tobytes()).decode()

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
        tray_angle.save_feature(path, self.reg)
        self.name = name
        return self.state()

    def load(self, body: dict) -> dict:
        name, path = self._file(body)
        reg = tray_angle.load_feature(path)
        if not isinstance(reg.get("photo"), str) or not reg["photo"]:  # 사진을 함께 저장하기 전에 등록한 것
            reg |= {"photo": self._jpeg(tray_angle.height_picture(reg)), "photo_old": True}
        self.reg, self.name, self.picked = reg, name, None
        if self.scene is not None:
            self._measure_all()
        return self.state()

    # ---------- 놓는 위치 ----------

    def _place(self) -> dict:
        path = self.main_dir / "tray_place.json"
        try:
            saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            return self._checked_place({**PLACE, **saved})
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
            raise SystemExit(f"손끝 높이는 자동(0) 또는 {TIP_MIN_MM:g}~60 mm로 넣으세요.")
        out["count"], out["preset"] = int(out["count"]), int(out["preset"])
        return out

    def set_place(self, body: dict) -> dict:
        place = self._checked_place(body)
        if self.scene is None:
            raise SystemExit("먼저 사진을 찍으세요. 사진을 보고 놓는 위치를 정합니다.")
        self._check_in_area(place)
        (self.main_dir / "tray_place.json").write_text(json.dumps(place, ensure_ascii=False, indent=2), encoding="utf-8")
        self.job = {}
        return self.state() | {"far": self._far_slots(place)}

    def _check_in_area(self, place: dict) -> None:
        for n in range(place["count"]):
            x, y = self._slot_xy(place, n)
            if not all(low <= v <= high for v, (low, high) in zip((x, y), WORK_AREA)):
                raise SystemExit(f"놓을 칸 {n + 1}(X {x:.0f}, Y {y:.0f})이 작업 영역 밖입니다. 그림의 흰 점선 안으로 옮기고 저장하세요.")

    def _far_slots(self, place: dict) -> list[int]:
        """어떤 손목 각도에서는 팔이 닿지 않는 칸(1부터). 실제로 옮길 때는 plan이 그 부품의 각도로 다시 본다."""
        mp = pick_engine._load_move_path(self.app.root)
        limits = mp.robot_io.load_limits(self.app.root / "robot" / "robot.json")
        put_z = (self.scene["table_z"] if self.scene else FAKE_TABLE_Z) + TIP_MIN_MM + place["dz"] + SETTLE_MM
        far = []
        for n in range(place["count"]):
            x, y = self._slot_xy(place, n)
            poses = [mp.robot_io.Pose(x, y, z, (*limits.tool_rotation_deg[:2], float(rz))) for rz in range(-150, 151, 30) for z in (mp.SAFE_Z_MM, put_z)]
            if pick_engine.reach(self.app.root, self.app.real, limits, poses)[2]:
                far.append(n + 1)
        return far

    def here(self, _body: dict) -> dict:
        """지금 손가락 끝의 X, Y. 첫 칸 위에 로봇을 세워 두고 자리를 읽을 때 쓴다. 로봇은 움직이지 않고 저장도 하지 않는다."""
        io = pick_engine.load_robot_io(self.app.root)
        limits = io.load_limits(self.app.root / "robot" / "robot.json")
        now, joints = io.read_now(self.app.real, limits)
        w = self._tools()
        tip = io.to_tip(self._true_length(w, joints, now) if self.app.real else limits, now)
        x, y = self._to_photo(w, tip.x_mm, tip.y_mm, tip.rotation_deg[2])  # 옮길 때 넣는 보정을 미리 뺀다. 그래야 지금 자리로 돌아온다
        return {"ok": True, "x": round(x, 1), "y": round(y, 1)}

    def _used_path(self):
        return self.main_dir / "captures" / ("tray_used.json" if self.app.real else "tray_used_sample.json")

    def _used(self) -> list[int]:
        """부품을 놓은 칸(0부터)."""
        path = self._used_path()
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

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
        return place["x"] + n // 3 * place["step"], place["y"] + n % 3 * place["step"]

    # ---------- 집어서 돌려 놓는 경로 ----------

    def _tools(self) -> dict:
        root, robot_dir = self.app.root, self.app.root / "robot"
        move_path = pick_engine._load_move_path(root)
        limits = move_path.robot_io.load_limits(robot_dir / "robot.json")
        settings = pick_engine.read_settings(root)
        with pick_engine.overrides(move_path, settings):
            wrist, jaw_off = move_path.WRIST_RZ_RANGE_DEG, move_path.JAW_OFFSET_FROM_TOOL_X_DEG
        fix = None if self.app.nooffset or not self.app.real else self._read_fix(robot_dir / "grip_fix.json")
        w = {
            "mp": move_path, "io": move_path.robot_io, "limits": limits, "wrist": wrist, "jaw_off": jaw_off, "gio": pick_engine._load_gripper_io(root), "checks": pick_engine._load_grasp_check(root),
            "fix": fix, "saved_home": limits.home_pose, "offset": (None if self.app.nooffset or fix else pick_engine._read_offset(move_path, robot_dir, self.app.real)) or {"dx_mm": 0.0, "dy_mm": 0.0},
            "save_home": angle_check.load_save_home(robot_dir), "k": self.app._camera()[0], "place": self._place(),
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
        fix, home = self._fix_matrix(w), self.app._camera()[1]
        return fix @ t @ np.linalg.inv(home) @ np.linalg.inv(fix) @ home

    def _grip_h(self, w: dict, part: dict) -> float:
        """작업대 기준 손끝 높이를 계산하고 부품별 접촉 깊이를 확인한다."""
        # 자동 목표는 돌출부를 포함한 제품 전체의 중간이다.
        # 실제로 물 수 있는 깊이는 기존처럼 몸통(경사면은 전체)에서 확인한다.
        top = part["top"]
        contact_height = top if "tilt" in self.reg else part["body"]
        if not (math.isfinite(top) and math.isfinite(contact_height) and 0 < contact_height <= top):
            raise ValueError("깊이 영상에서 유효한 부품 높이를 측정할 수 없습니다")
        grip_h = w["place"]["tip"]
        if grip_h == 0:
            limits = w["limits"]
            min_z = max(limits.z_min_mm, limits.workspace_mm[2][0])
            pick_floor = self.scene["table_z"]
            place_floor = pick_floor + w["place"]["dz"]
            grip_h = max(top / 2, TIP_MIN_MM, min_z - pick_floor, min_z - place_floor - SETTLE_MM)
        if contact_height - grip_h < HOLD_MIN_MM:
            raise ValueError(f"전체 높이 {top:.1f} mm, 접촉면 높이 {contact_height:.1f} mm, "
                             f"손끝 높이 {grip_h:.1f} mm에서 {HOLD_MIN_MM:g} mm 이상 물 수 없습니다")
        w["checks"].checked_depth(top - grip_h, top, w["gio"].JAW_LENGTH_MM, self.app.real)
        return grip_h

    def _pick_path(self, w: dict, i: int, gone: set[int], slot: int) -> dict:
        """부품 i를 집어 slot 칸에 돌려 놓는 경로 6개. 할 수 없으면 ValueError."""
        limits, r, part, scene = w["limits"], self.results[i], self.scene["parts"][i], self.scene
        grip_h = self._grip_h(w, part)
        # 손목 각도: 턱을 댈 수 있는 방향, 턱 3개 가운데 첫 턱으로 삼을 것, 구분되지 않는 방향 가운데 놓을 쪽을 모두 늘어놓는다
        g, label, mid = w["gio"], scene["labels"][scene["v"], scene["u"]], (r["x_mm"], r["y_mm"])
        (low, high), home_rz, period = w["wrist"], limits.tool_rotation_deg[2], self.reg["period"]
        lean = w["fix"]["turn_deg"] if w["fix"] else 0.0  # 사진 각도 - 로봇 각도
        own = scene["p"][label == part["id"]]
        ways = [(a, b) for jaw in grip_touch.jaw_choices(own, mid, part["body"], r["deg"]) for m in range(-6, 7) for n in range(-3, 4)
                if low <= (a := r["deg"] + jaw - w["jaw_off"] - lean + 120 * m) <= high and low <= (b := a + tray_angle.wrap(self.reg["dir"] - r["deg"]) + period * n) <= high and abs(b - a) <= TURN_MAX_DEG]
        if not ways:
            raise ValueError("손목이 돌 수 있는 범위 안에서 집고 놓을 방법이 없습니다")
        turns: dict[float, list] = {}  # 첫 턱 각도(사진 좌표)마다 (집을 때, 놓을 때) 손목 각도. 덜 도는 것부터. 120° 돌린 것은 같은 자리다
        for q in sorted(ways, key=lambda q: abs(q[0] - home_rz) + abs(q[1] - q[0])):
            turns.setdefault(round((q[0] + w["jaw_off"] + lean) % 120, 3), []).append(q)

        # 턱 자리와 닫히는 길. 이미 옮긴 부품은 없는 것으로 본다
        near = np.hypot(scene["p"][:, 0] - r["x_mm"], scene["p"][:, 1] - r["y_mm"]) < 100
        pts, label = scene["p"][near].T.copy(), label[near]
        pts[2][np.isin(label, [scene["parts"][n]["id"] for n in gone])] = 0.0
        small = ~np.isin(label, [q["id"] for q in scene["parts"] + scene["away"]]) & (np.hypot(pts[0] - r["x_mm"], pts[1] - r["y_mm"]) < 35)  # 몸통에 가려 떨어져 보이는 자기 조각과 가장자리
        bare = np.stack([q.ravel() for q in np.meshgrid(r["x_mm"] + np.arange(-80, 81, 2.0), r["y_mm"] + np.arange(-80, 81, 2.0))] + [np.zeros(81 * 81)])
        pts = np.c_[pts, bare]  # 사진 밖이나 그림자인 턱 자리는 빈 것으로 보고, 화면에서 사람이 눈으로 확인하게 한다(run의 clear_ok)
        mine = np.r_[(label == part["id"]) | small, np.zeros(bare.shape[1], bool)]

        def build(jaw0: float, c: grip_touch.Contact) -> dict:
            """이 자리로 집어 놓는 일. 턱이 다른 것에 걸리거나 팔이 못 가면 ValueError."""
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
                return {"i": i, "slot": slot, "turn": place_rz - grip_rz, "path": path, "grip_h": grip_h, "wide": c.reach * 2, "aside": math.dist((c.x, c.y), mid), "depth": part["top"] - grip_h}
            raise why

        jaw = grip_touch.Jaw(g.JAW_WIDTH_MM, g.JAW_THICK_MM, g.JAW_CLOSED_DIAMETER_MM, g.JAW_OPEN_DIAMETER_MM)
        return grip_touch.search(own, mid, grip_h, list(turns), jaw, build)

    def _grip_path(self, w: dict, mid: tuple[float, float], grip: tuple[float, float], grip_h: float, grip_rz: float, place_rz: float, slot: int) -> list:
        """사진 좌표 grip에서 집어 부품 가운데(mid)가 slot 칸에 오게 놓는 경로 6개. 팔이 못 가면 ValueError."""
        mp, limits, place, scene, (gx, gy) = w["mp"], w["limits"], w["place"], self.scene, grip
        # 비켜 잡은 만큼 놓을 때도 비켜야 부품 가운데가 칸에 온다. 비킨 방향은 부품과 함께 돈다
        (slot_x, slot_y), turn = self._slot_xy(place, slot), math.radians(place_rz - grip_rz)
        dx, dy = gx - mid[0], gy - mid[1]
        put = slot_x + dx * math.cos(turn) - dy * math.sin(turn), slot_y + dx * math.sin(turn) + dy * math.cos(turn)
        sx, sy = self._to_robot(w, *put, place_rz)  # 칸도 사진에서 고른 자리라 집을 자리처럼 보정한다
        (x, y), tip_z, put_z = self._to_robot(w, gx, gy, grip_rz), scene["table_z"] + grip_h, scene["table_z"] + grip_h + place["dz"] + SETTLE_MM
        rx, ry, _ = limits.tool_rotation_deg
        at = lambda px, py, z, rz: w["io"].Pose(px, py, z, (rx, ry, rz))
        path = [
            ("부품 위", at(x, y, mp.SAFE_Z_MM, grip_rz), mp.TRAVEL_MM_S), ("집는 높이", at(x, y, tip_z, grip_rz), mp.NEAR_MM_S), ("다시 부품 위", at(x, y, mp.SAFE_Z_MM, grip_rz), mp.NEAR_MM_S),
            ("놓을 칸 위", at(sx, sy, mp.SAFE_Z_MM, place_rz), mp.TRAVEL_MM_S), ("놓는 높이", at(sx, sy, put_z, place_rz), mp.NEAR_MM_S), ("다시 놓을 칸 위", at(sx, sy, mp.SAFE_Z_MM, place_rz), mp.NEAR_MM_S),
        ]
        path[3] = (*path[3][:2], pick_engine._turn_speed(path[3][2], path[2][1], path[3][1]))
        try:
            mp.check_path(path, limits)
        except w["io"].SafetyError as e:
            raise ValueError(str(e)) from None
        why = pick_engine.reach(self.app.root, True, limits, [pose for _, pose, _ in path])[2]
        if why:
            raise ValueError(why)
        return path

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

    def _check_slots(self, w: dict) -> None:
        """남은 칸이 부품과 겹치지 않고, 사진에 보이는 칸은 비었는지 본다. 걸리면 SystemExit."""
        p = self.scene["p"]
        if all(n in self._used() for n in range(w["place"]["count"])):
            raise SystemExit("놓을 칸이 모두 찼습니다. 부품을 치우고 「칸을 비웠음」을 누르세요. 로봇은 움직이지 않았습니다.")
        self._check_in_area(w["place"])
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
        limit = TOP_LIMIT_Z_MM - self.scene["table_z"]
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
        lost = [i for i, r in enumerate(self.results) if r["deg"] is None and len(used) < w["place"]["count"]]
        if not steps and not lost:
            raise SystemExit("옮길 수 있는 부품이 없습니다. " + " ".join(f"{i + 1}번: {why}." for i, why in skip.items()))
        lines = [f"{s['i'] + 1}번 → {s['slot'] + 1}번 칸, {abs(s['turn']):.0f}° 돌림, 전체 높이 {s['depth'] + s['grip_h']:.1f} mm, 맨 위에서 {s['depth']:.1f} mm 하강(손끝은 작업대 위 {s['grip_h']:.1f} mm), 세 손가락은 지름 {s['wide']:.0f} mm에서 닿음(부품 가운데에서 {s['aside']:.0f} mm 비켜 잡음)" for s in steps] + [f"{i + 1}번: 수직 위에서 다시 찍고, 재어지면 옮김" for i in lost] + [f"{i + 1}번은 지금 집을 수 없음: {why}" for i, why in skip.items()]
        lines += [f"주의: {n + 1}번 칸은 사진에 다 보이지 않습니다. 비었는지 직접 보세요" for n in range(w["place"]["count"]) if n not in self._used() and self._unseen(*self._slot_xy(w["place"], n))]
        self.job = {"token": secrets.token_hex(4), "place": w["place"]}
        far = steps[0]["path"] if steps else []
        return self.state() | {"token": self.job["token"], "lines": lines, "first": [f"{name}  X {q.x_mm:.0f}, Y {q.y_mm:.0f}, Z {q.z_mm:.0f} mm" for name, q, _ in far]}

    # ---------- 수직 위에서 다시 찍기 ----------

    def _reachable(self, w: dict) -> list[tuple]:
        """작업 범위 안에서 팔이 닿는 손가락 끝 자리와 그때의 카메라 자리."""
        move_path, limits = w["mp"], w["limits"]
        if self.spots is None:
            (x0, x1), (y0, y1), _ = limits.workspace_mm
            found = []
            for x in np.arange(x0 + 10, x1 - 10, SPOT_STEP_MM):
                for y in np.arange(y0 + 10, y1 - 10, SPOT_STEP_MM):
                    tip = move_path.robot_io.Pose(float(x), float(y), move_path.SAFE_Z_MM, limits.tool_rotation_deg)
                    _, joints, why = pick_engine.reach(self.app.root, True, limits, [tip])
                    if why:
                        continue
                    try:
                        found.append((tip, joints[0], self._camera_at(w, move_path.robot_io.to_flange(limits, tip), joints[0])))
                    except SystemExit:  # 6번 축이 카메라를 보정한 범위 밖인 자리
                        continue
            self.spots = found
        return self.spots

    def _best_spot(self, w: dict, part: dict):
        """부품을 가장 바로 위에서 볼 수 있는 (손가락 끝 자세, 관절값). 없으면 None."""
        z, best, best_far = self.scene["table_z"] + part["top"], None, math.inf
        for tip, joints, t in self._reachable(w):
            c = (np.array([*part["mid"], z]) - t[:3, 3]) @ t[:3, :3]
            u, v = c[0] / c[2] * w["k"]["fx"] + w["k"]["cx"], c[1] / c[2] * w["k"]["fy"] + w["k"]["cy"]
            far = math.dist(part["mid"], t[:2, 3])
            if VIEW_U[0] <= u <= VIEW_U[1] and VIEW_V[0] <= v <= VIEW_V[1] and far < best_far:
                best, best_far = (tip, joints), far
        return best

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
        self.steps = [s for s in self.steps if not s["run"]]
        robot = gripper = None
        held, moved, reason = False, False, ""
        try:
            with self._step("로봇과 그리퍼 연결"):
                robot = io.connect(self.app.real, limits)
                with self._gripper_setting(w):
                    gripper = pick_engine.connect_gripper(self.app.real, limits, robot, self.app.root, self.name)
                io.require_home(robot, limits)
                if self.app.real:
                    limits = w["limits"] = self._true_length(w, robot.joints_deg(), robot.tool_pose())

            def switch(close: bool) -> None:
                nonlocal held
                (gripper.grip if close else gripper.release)()
                held = close
                if self.app.real:
                    time.sleep(CLOSE_WAIT_S if close else w["gio"].GRIP_WAIT_S)
                    if not close:  # 열기 신호를 놓친 적이 있다(12/29). 한 번 더 껐다 켠다. 이미 열렸으면 움직이지 않는다
                        gripper._now = [None] * len(GRIPPER_DOS)
                        gripper.release()
                        time.sleep(w["gio"].GRIP_WAIT_S)
                if not gripper.settled(w["gio"].GRIP_WAIT_S):
                    raise io.SafetyError("그리퍼가 여닫는 시간을 다 기다리지 못했습니다.")

            def look_placed(i: int, slot: int, up) -> None:
                """놓고 곧게 올라온 자리(up)에서는 그리퍼가 부품을 가린다. 카메라가 부품 바로 위에 오게 옆으로 비켜 찍는다."""
                spot = self._best_spot(w, {"mid": self._slot_xy(w["place"], slot), "top": self.scene["parts"][i]["top"]})
                if spot is None:
                    return  # 촬영 대기 자세에서 확인한다
                tip, joints = spot
                with self._step(f"{i + 1}번: 카메라를 놓은 부품 바로 위로 이동"):
                    io.move_to(robot, limits, tip, pick_engine._turn_speed(w["mp"].TRAVEL_MM_S, up, tip))
                    flange = pick_engine._settled_pose(robot, io.to_flange(limits, tip))
                if flange is None:
                    raise io.SafetyError("로봇이 보고한 자세가 찍을 자리와 다릅니다.")
                self._check_placed(w, [self.results[i]], self._camera_at(w, flange, robot.joints_deg() if self.app.real else joints), True)

            def carry() -> None:
                """지금 집을 수 있는 부품을 모두 옮긴다."""
                nonlocal moved
                while step := self._next_pick(w, self.gone, self._used(), skip):
                    i, slot = step["i"], step["slot"]
                    for n, (_, pose, speed) in enumerate(step["path"], 1):
                        moved = True
                        with self._step(f"{i + 1}번: {STEP_NAMES[n - 1]}"):
                            io.move_to(robot, limits, pose, speed, xy_free=n >= w["mp"].PLACE_FROM)
                        if n == pick_engine.GRIP_AT:
                            self.gone.add(i)  # 여기서부터 제자리에 없다. 멈추면 다시 찍게 한다
                            with self._step(f"{i + 1}번: 그리퍼 닫기"):
                                switch(True)
                        elif n == pick_engine.RELEASE_AT:
                            self._set_used([*self._used(), slot])  # 여는 도중 멈춰도 이 칸에 또 놓지 않게 먼저 적는다
                            with self._step(f"{i + 1}번: 그리퍼 열기"):
                                switch(False)
                            self.results[i] |= {"slot": slot + 1}
                            self._fake_move(i, slot, step["turn"], w["place"])
                    look_placed(i, slot, step["path"][-1][1])
                    self._draw()

            with self._step("그리퍼 벌리기"):
                switch(False)
            carry()
            for i, part in enumerate(self.scene["parts"]):
                if self.results[i]["deg"] is not None or i in self.gone:
                    continue
                if len(self._used()) >= w["place"]["count"]:
                    break
                spot = self._best_spot(w, part)
                if spot is None:
                    self.results[i] |= {"why": self.results[i]["why"] + ". 카메라를 이 부품 위로 옮길 수 없습니다"}
                    continue
                tip, joints = spot
                moved = True
                with self._step(f"{i + 1}번: 카메라를 수직 위로 이동"):
                    io.move_to(robot, limits, tip, w["mp"].TRAVEL_MM_S)
                    flange = pick_engine._settled_pose(robot, io.to_flange(limits, tip))
                if flange is None:
                    raise io.SafetyError("로봇이 보고한 자세가 찍을 자리와 다릅니다.")
                t = self._camera_at(w, flange, robot.joints_deg() if self.app.real else joints)
                with self._step(f"{i + 1}번: 수직 위에서 촬영과 각도 계산"):
                    self.results[i] = self._again(i, part, w["k"], t)
                self._draw()
                carry()
            with self._step("촬영 대기 자세로 복귀"):
                io.move_home(robot, limits, xy_free=True)  # 마지막 자리는 놓을 칸 위일 수 있다. 방금 경로 검사를 통과한 자리다
            if left := [q for q in self.results if q.get("slot") and (q.get("check") or {}).get("deg") is None]:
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
                if i not in self.gone:
                    self.results[i] |= {"left": why}
            self._log(self.results, reason)
            self._log_times()
            self._draw()
        return self.state() | {"ok": not reason, "reason": reason, "need_home": bool(reason) and moved}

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
        try:
            with self._step(f"놓은 뒤 촬영({where})"):
                color, depth = self._photo(t)
            with self._step("놓은 뒤 각도 확인"):
                scene = tray_angle.find_parts(depth, w["k"], t)
                if over and abs(scene["table_z"] - self.scene["table_z"]) > angle_check.TABLE_TOL_MM:
                    raise ValueError(f"작업대 높이가 처음 사진과 {scene['table_z'] - self.scene['table_z']:+.0f} mm 달라 카메라 자리를 믿을 수 없습니다")
                found = [tray_angle.measure(self.reg, q) for q in scene["parts"]]
                for r in placed:
                    x, y = self._slot_xy(w["place"], r["slot"] - 1)
                    m = min(found, key=lambda q: math.dist((q["x_mm"], q["y_mm"]), (x, y)))
                    dist = math.dist((m["x_mm"], m["y_mm"]), (x, y))
                    if dist > SAME_PART_MM:
                        stay = any(math.dist((q["x_mm"], q["y_mm"]), (r["x_mm"], r["y_mm"])) < SAME_PART_MM for q in found)
                        r["check"] = {"deg": None, "why": "집지 못했습니다. 부품이 처음 자리에 그대로 있습니다" if stay else f"놓을 자리에서 {SAME_PART_MM:.0f} mm 안에 부품이 없습니다"}
                    elif m["deg"] is None:
                        r["check"] = {"deg": None, "why": m["why"]}
                    else:
                        r["check"] = {"deg": m["deg"], "off": float(tray_angle.wrap(m["deg"] - self.reg["dir"], self.reg["period"])), "dist": dist, "why": "", "where": where}
                cv2.imencode(".png", tray_angle.draw(color, scene, found))[1].tofile(self.app.image_path("tray_after"))
                self.after = True
        except (SystemExit, OSError, ValueError, cv2.error) as e:
            for r in placed:
                r["check"] = {"deg": None, "why": str(e)}

    def _fake_move(self, i: int, slot: int, turn: float, place: dict) -> None:
        """연습: 가상 부품을 놓은 칸으로 옮긴다. 놓인 각도를 실제 방향에서 계산해 오차를 낸다."""
        if not self.poses:
            return
        r = self.results[i]
        n = min((n for n, q in enumerate(self.poses) if len(q) == 3), key=lambda n: math.dist(self.poses[n][:2], (r["x_mm"], r["y_mm"])))
        deg = self.poses[n][2] + turn
        self.poses[n] = (*self._slot_xy(place, slot), deg, "놓음")
        if "fake_off" in self.reg:
            r["put_err"] = abs(tray_angle.wrap(deg + self.reg["fake_off"] - self.reg["dir"], self.reg["period"]))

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
            if out["deg"] is not None and math.dist((out["x_mm"], out["y_mm"]), (spot["x_mm"], spot["y_mm"])) > MOVED_MM:
                return lost | {"why": f"다시 찍은 자리가 처음과 {MOVED_MM:.0f} mm 넘게 다릅니다. 부품이 움직였는지 보세요"}
            return out | spot
        except (SystemExit, OSError, ValueError, cv2.error) as e:
            return lost | {"why": str(e)}

    def _log(self, results: list[dict], stopped: str = "") -> None:
        if not self.app.real or not results:
            return
        num = lambda x, n: "" if x is None else round(x, n)
        deg = lambda x: "" if x is None else round(tray_angle.shown(x), 2)
        rows = []
        for n, r in enumerate(results, 1):
            c = r.get("check") or {}
            rows.append([self.name or "(저장 안 함)", n, num(r["x_mm"], 1), num(r["y_mm"], 1), deg(r["deg"]), num(r["score"], 3), "부품 위" if r["over"] else "촬영 대기 자세", r.get("slot", ""),
                         deg(self.reg["dir"]), deg(c.get("deg")), num(c.get("off"), 2), num(c.get("dist"), 1), r["why"] or r.get("left", "") or c.get("why", "") or stopped])
        self._append("tray_angles.csv", ["등록 이름", "번호", "x_mm", "y_mm", "특이점 각도_deg", "일치 점수", "찍은 자리", "놓은 칸", "놓을 각도_deg", "놓은 뒤 각도_deg", "각도 차이_deg", "위치 차이_mm", "이유"], rows)

    def _log_times(self) -> None:
        if self.app.real:
            self._append("tray_times.csv", ["순서", "단계", "걸린 시간_s"], [[n, s["name"], round(s["s"], 2)] for n, s in enumerate(self.steps, 1)])

    def _append(self, name: str, header: list[str], rows: list[list]) -> None:
        path = self.main_dir / name
        fresh, now = not path.exists(), datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with path.open("a", newline="", encoding="utf-8-sig" if fresh else "utf-8") as f:
            w = csv.writer(f)
            if fresh:
                w.writerow(["시각", *header])
            w.writerows([now, *row] for row in rows)
