"""부품 방향 정렬 — 집기 → 돌려서 놓기 → 다시 찍어 확인 → 틀어지면 다시 맞추기(최대 retry번) → 그래도 안 되면 통에 빼기.

실행: python align.py               연습. 가짜 작업대, 연습 로봇. 아무것도 움직이지 않는다
      python align.py real air      실제 로봇을 AIR_MM 높이 띄워 빈손으로 한 번 움직인다. 그리퍼는 닫지 않는다
      python align.py real          실제로 집는다. settings.json의 checked 세 개가 모두 true여야 한다
      part=oldham_disc              부품 바꾸기 (기본은 settings.json의 part)
      seed=3                        연습 장면 바꾸기
      detail                        로봇에 보내는 이동을 모두 출력
- 바탕: code/D9/9_app.py와 pick_engine.py의 순서. 로봇·그리퍼·카메라·안전 검사는 code/D5, D6, D8 파일을 고치지 않고 불러 쓴다
- 사진은 로봇이 홈 포즈(촬영 대기 자세)에 있을 때만 찍는다. 이동은 모두 robot_io.move_to의 안전 검사를 거친다
- 이동 중에는 이 프로그램으로 멈출 수 없다. 펜던트 비상정지를 누른다
결과: captures/ 폴더에 사진과 align.db(연습은 align_practice.db)
"""

import contextlib
import importlib
import io
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import align_db
import sim
import vision

HERE = Path(__file__).resolve().parent
# 로봇, 카메라, 그리퍼 파일(D5~D8)이 있는 수업 저장소의 code 폴더. 이 폴더가 수업 저장소의 project 안에 있거나, 수업 저장소(team-robot-lab)와 나란히 있으면 찾는다
CODE = next((p for p in (HERE.parents[1] / "code", HERE.parents[1] / "team-robot-lab" / "code", HERE.parents[2] / "vision-ai-robot-lab" / "code") if (p / "D6" / "robot_io.py").exists()), None)
if CODE is None:
    raise SystemExit(f"수업 저장소를 찾지 못했습니다. {HERE.parents[1] / 'team-robot-lab'} 자리에 team-robot-lab 폴더를 두세요.")
OUT = HERE / "captures"  # .gitignore의 captures/에 걸려 Git에 올라가지 않는다
for day in ("D6", "D8"):
    sys.path.insert(0, str(CODE / day))
robot_io = importlib.import_module("robot_io")
gripper_io = importlib.import_module("gripper_io")

AIR_MM = 100.0       # 공중 연습에서 띄우는 높이. 그리퍼 길이가 50 mm 틀려도 부품에 닿지 않는다
PLACE_GAP_MM = 1.0   # 놓을 때 바닥에서 이만큼 위에서 연다
BIN_GAP_MM = 15.0    # 통에는 이만큼 위에서 놓는다
SPOT_MM = 45.0       # 놓는 자리와 통에서 이 거리 안에 있는 물건은 트레이 물건으로 보지 않는다
JAW_GAP_MM = 3.0     # 벌린 턱과 옆 물건 사이 여유
FLOOR_GAP_MM = 4.0   # 손가락 끝이 받침 위로 적어도 이만큼은 떠 있어야 한다
WRIST_DEG = (-150.0, 150.0)  # code/D9/pick_settings.json과 같은 가정값. 강사에게 확인한다
# 연습에서만 쓰는 어림 시간(s). 실제 장비는 시계로 잰다
FAKE_PHOTO_S, FAKE_HOME_S, FAKE_WRIST_DEG_S = 3.7, 3.0, 45.0


class Stop(Exception):
    """더 가면 안 되어 멈췄다. 사람이 보고 처음부터 다시 실행한다."""


class Cell:
    """로봇, 그리퍼, 카메라. 연습이면 가짜 작업대(sim.World)를 쓴다."""

    def __init__(self, s: dict, part: dict, real: bool, air: bool, seed: int, detail: bool) -> None:
        self.s, self.part, self.real, self.air, self.detail = s, part, real, air, detail
        self.robot = self.gripper = self.camera = self.world = None
        self.holding = False
        self.fake_s = 0.0
        self.limits = robot_io.load_limits(CODE / "D6" / "robot.json")
        if self.limits.home_pose is None:
            raise SystemExit("robot.json에 홈 포즈가 없습니다. code/D6에서 python 1_save_home.py real을 먼저 실행하세요.")
        offset = json.loads((CODE / "D6" / "offset.json").read_text(encoding="utf-8")) if (CODE / "D6" / "offset.json").exists() else {}
        self.offset = (float(offset.get("dx_mm", 0.0)), float(offset.get("dy_mm", 0.0)))  # 사진 좌표 + offset = 로봇에 보낼 좌표
        floor = vision.read_depth(CODE / "D5" / "captures" / "floor_depth.tiff")
        self.cam = vision.Camera(CODE, floor)
        self.place, self.bin = tuple(s["place_xy_mm"]), tuple(s["bin_xy_mm"])
        self.tip = robot_io.to_tip(self.limits, self.limits.home_pose)
        if not real:
            self.world = sim.World(floor, self.cam, self.offset, seed)
            self.world.fill(s["part"])

    # ---------- 연결 ----------

    def open(self) -> None:
        if self.real:
            self.camera = self._open_camera()
        with self._quiet():
            self.robot = robot_io.connect(self.real, self.limits)
            gripper_io.WAIT_PRESET = self.s["wait_preset"]
            gripper_io.GRIP_PRESET_BY_CLASS = {self.s["part"]: self.part["grip_preset"]}
            self.gripper = gripper_io.connect_gripper(self.real, self.limits, self.robot, self.s["part"])
        if not robot_io.at_home(self.robot, self.limits):
            raise Stop("로봇이 촬영 대기 자세가 아닙니다. 9_app.py의 「촬영 대기 자세로 보내기」로 보낸 뒤 다시 실행하세요.")

    def _open_camera(self):
        """D5 1_capture_scene.py의 연결을 그대로 쓴다. 그 파일은 code/D5 폴더에서 돈다고 보고 captures/camera.json을 읽는다."""
        before = Path.cwd()
        sys.path.insert(0, str(CODE / "D5"))
        try:
            os.chdir(CODE / "D5")
            try:
                self.scene = importlib.import_module("1_capture_scene")
            except ModuleNotFoundError as e:
                raise SystemExit(f"카메라 SDK가 없습니다({e.name}). 카메라를 쓰는 노트북에서 실행하세요.") from None
            return self.scene.connect_saved()
        finally:
            os.chdir(before)

    def close(self) -> None:
        for thing, off in ((self.gripper, "disconnect"), (self.robot, "close"), (self.camera, "disconnect")):
            if thing is not None:
                getattr(thing, off)()

    def _quiet(self):
        """연습 로봇과 그리퍼가 찍는 줄을 숨긴다. detail이면 보여 준다. 실제 장비의 안내는 늘 보여 준다."""
        return contextlib.nullcontext() if self.real or self.detail else contextlib.redirect_stdout(io.StringIO())

    def clock(self) -> float:
        return time.monotonic() if self.real else self.fake_s

    # ---------- 좌표 ----------

    def seen(self, xy: tuple[float, float]) -> tuple[float, float]:
        """로봇 좌표 → 사진 좌표."""
        return xy[0] - self.offset[0], xy[1] - self.offset[1]

    def base_mm(self, x: float, y: float) -> float:
        """사진 좌표 (x, y)의 받침 두께. 놓는 자리는 패드, 나머지는 트레이."""
        return self.s["pad_thick_mm"] if math.dist((x, y), self.seen(self.place)) < SPOT_MM else self.s["tray_thick_mm"]

    # ---------- 찍기 ----------

    def shoot(self) -> tuple[np.ndarray, list[dict]]:
        """홈 포즈에서 찍어 (컬러, 찾은 물건들)."""
        if not robot_io.at_home(self.robot, self.limits):
            raise Stop("홈 포즈가 아니라 찍지 않았습니다.")
        if self.real:
            shot = self.scene.capture(self.camera)
            if shot is None:
                raise Stop("카메라가 사진을 찍지 못했습니다. 전원과 케이블을 보세요.")
        else:
            shot = self.world.shoot()
            self.fake_s += FAKE_PHOTO_S
        color, depth = shot
        return color, vision.find(depth, self.cam, self.part, self.base_mm)

    def save(self, name: str, color: np.ndarray, items: list[dict]) -> Path:
        path = OUT / "photos" / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".png", vision.draw(color, self.cam, items, self.part["target_deg"]))[1].tofile(path)
        return path

    # ---------- 경로 ----------

    def path(self, item: dict, to: tuple[float, float], turn: float, items: list[dict], gap: float) -> list[tuple]:
        """item을 집어 turn만큼 돌려 to(로봇 좌표)에 놓는 경유점. 하나라도 위험하면 Stop. 로봇은 움직이지 않는다."""
        s, cam = self.s, self.cam
        rx, ry, _ = self.limits.tool_rotation_deg
        home_rz = self.limits.home_pose.rotation_deg[2]
        # 둥근 몸통은 어느 각도로 잡아도 같다. 반은 집기 전에, 반은 집은 뒤에 돌면 손목이 한쪽으로 90°를 넘지 않는다
        rz_pick, rz_place = home_rz - turn / 2, home_rz + turn / 2
        for rz in (rz_pick, rz_place):
            if not WRIST_DEG[0] <= rz <= WRIST_DEG[1]:
                raise Stop(f"손목 각도 {rz:.0f}°가 범위 밖입니다.")
        up = item["top_mm"] - self.part["grip_depth_mm"]  # 받침에서 손가락 끝까지
        if up < FLOOR_GAP_MM:
            raise Stop(f"집는 깊이가 깊어 손가락 끝이 받침에서 {up:.0f} mm까지 내려갑니다.")
        spot = self.seen(to)
        lift = AIR_MM if self.air else 0.0
        z_pick = cam.table_z(item["x"], item["y"]) + self.base_mm(item["x"], item["y"]) + up + lift
        z_place = cam.table_z(*spot) + self.base_mm(*spot) + up + gap + lift
        x, y = item["x"] + self.offset[0], item["y"] + self.offset[1]
        reach = s["open_diameter_mm"] / 2 + (gripper_io.JAW_THICK_MM or 8.0) + JAW_GAP_MM
        for where, (cx, cy) in (("집을 자리", (item["x"], item["y"])), ("놓을 자리", spot)):
            for o in items:
                if o is not item and math.dist((o["x"], o["y"]), (cx, cy)) < reach + o["half_mm"]:
                    raise Stop(f"{where} 옆 물건이 가까워 벌린 턱이 닿습니다. 사이를 더 벌리세요.")

        def at(px: float, py: float, z: float, rz: float):
            return robot_io.Pose(px, py, z, (rx, ry, rz))

        return self.route(at(x, y, z_pick, rz_pick), at(*to, z_place, rz_place), up, items)

    def route(self, pick, place, up: float, items: list[dict]) -> list[tuple]:
        """집는 자세와 놓는 자세를 잇는 경유점. 높이와 작업 범위를 모두 검사한다. up은 받침에서 손가락 끝까지."""
        s, cam = self.s, self.cam
        (x, y, z_pick), (px, py, z_place) = (pick.x_mm, pick.y_mm, pick.z_mm), (place.x_mm, place.y_mm, place.z_mm)
        rx, ry, rz_pick = pick.rotation_deg
        rz_place, home_rz = place.rotation_deg[2], self.limits.home_pose.rotation_deg[2]

        def at(px: float, py: float, z: float, rz: float):
            return robot_io.Pose(px, py, z, (rx, ry, rz))

        fast, slow, safe = s["travel_mm_s"], s["near_mm_s"], max(s["safe_z_mm"], z_pick, z_place)
        tallest = max(cam.table_z(o["x"], o["y"]) + self.base_mm(o["x"], o["y"]) + o["top_mm"] for o in items)
        if safe - up < tallest + 20:
            raise Stop(f"safe_z_mm이 낮아 들고 가는 부품이 다른 물건에 닿을 수 있습니다. {tallest + 20 + up:.0f} 이상으로 올리세요.")
        points = [
            ("부품 위", at(x, y, safe, rz_pick), fast), ("집기", pick, slow), ("들기", at(x, y, safe, rz_pick), slow),
            ("놓을 곳 위", at(px, py, safe, rz_place), fast), ("놓기", place, slow), ("올라오기", at(px, py, safe, rz_place), slow),
        ]
        if abs(rz_place - rz_pick) > 90:  # 한 번에 180° 가까이 돌면 로봇이 어느 쪽으로 돌지 알 수 없다. 가운데에서 홈 각도를 지나게 나눈다
            points.insert(3, ("옮기는 중", at((x + px) / 2, (y + py) / 2, safe, home_rz), fast))
        for name, pose, speed in points:
            try:
                robot_io.check_pose(self.limits, pose, speed)
            except robot_io.SafetyError as e:
                raise Stop(f"{name}: {e}") from None
        return points

    # ---------- 움직이기 ----------

    def _move(self, pose, speed: float) -> None:
        with self._quiet():
            robot_io.move_to(self.robot, self.limits, pose, speed)
        far = math.dist((pose.x_mm, pose.y_mm, pose.z_mm), (self.tip.x_mm, self.tip.y_mm, self.tip.z_mm))
        self.fake_s += max(far / speed, abs(pose.rotation_deg[2] - self.tip.rotation_deg[2]) / FAKE_WRIST_DEG_S)
        self.tip = pose

    def _hand(self, close: bool) -> None:
        """그리퍼를 닫거나 열고, 다 움직일 때까지 기다린다. 공중 연습에서는 아무것도 하지 않는다."""
        if self.air:
            return
        self.holding = self.holding or close  # 신호를 보내다 멈춰도 잡고 있다고 본다
        with self._quiet():
            (self.gripper.grip if close else self.gripper.release)()
        if self.real:
            time.sleep(gripper_io.GRIP_WAIT_S)
        else:
            (self.world.grip if close else self.world.release)(self.tip)
            self.fake_s += gripper_io.GRIP_WAIT_S + gripper_io.DO_OFF_HOLD_S
        self.holding = close

    def carry(self, points: list[tuple]) -> None:
        """경유점을 차례로 지나며 집고 놓은 뒤 홈으로 온다."""
        if not self.air:
            self._hand(close=False)
        for name, pose, speed in points:
            self._move(pose, speed)
            if self.air and name in ("집기", "놓기"):
                up = pose.z_mm - self.cam.table_z(*self.seen((pose.x_mm, pose.y_mm)))
                input(f"  [{name}] 손가락 끝에서 작업대까지 {up:.0f} mm여야 합니다. 자로 재고, 손을 뺀 뒤 Enter > ") if self.real else None
            if name == "집기":
                self._hand(close=True)
            elif name == "놓기":
                self._hand(close=False)
        self.home()

    def home(self) -> None:
        """손목을 되돌리며 홈 바로 아래까지 직선으로 간 뒤 홈으로 간다. 관절 이동(5°/s)만 쓰면 손목 90°를 되돌리는 데 18초가 걸린다."""
        tip = robot_io.to_tip(self.limits, self.limits.home_pose)
        self._move(robot_io.Pose(tip.x_mm, tip.y_mm, self.s["safe_z_mm"], tip.rotation_deg), self.s["travel_mm_s"])
        with self._quiet():
            robot_io.move_home(self.robot, self.limits)
        self.fake_s += FAKE_HOME_S + (self.limits.workspace_mm[2][1] - self.s["safe_z_mm"]) / self.limits.speed_max_mm_s  # move_home이 먼저 곧게 올린다
        self.tip = tip

    def next_slot(self) -> None:
        """합격했으니 벨트가 한 칸 간다. 지금은 벨트가 없어 사람이 받침을 민다."""
        if self.real:
            input("  합격. 로봇이 멈췄습니다. 받침을 비우거나 한 칸 밀고, 손을 뺀 뒤 Enter > ")
        else:
            self.world.clear(*self.place)


def near(items: list[dict], xy: tuple[float, float], mm: float = SPOT_MM) -> list[dict]:
    return sorted((o for o in items if math.dist((o["x"], o["y"]), xy) < mm), key=lambda o: math.dist((o["x"], o["y"]), xy))


def side(turn: float) -> str:
    return f"{'반시계' if turn > 0 else '시계'}로 {abs(turn):.0f}°"


class Run:
    """부품을 하나씩 정렬하고 기록한다."""

    def __init__(self, cell: Cell, job: int) -> None:
        self.cell, self.job, self.n = cell, job, 0
        self.ok, self.bad, self.unknown = 0, 0, []
        self.first_s, self.retry_s = [], []  # 한 번 맞추는 데, 다시 한 번 맞추는 데 걸린 시간
        self.stamp = datetime.now().strftime("%m%d_%H%M%S")

    def loop(self) -> None:
        cell, photo = self.cell, None
        while True:
            color, items = photo or cell.shoot()
            photo = None
            placed = near(items, cell.seen(cell.place))
            if placed:
                raise Stop("놓는 자리에 이미 물건이 있습니다. 치우고 다시 실행하세요.")
            tray = [o for o in items if o not in near(items, cell.seen(cell.bin))]
            self._note_unknown(color, tray)
            todo, blocked = None, []
            for o in (o for o in tray if o["known"]):
                turn = vision.turn_deg(o["deg"], cell.part["target_deg"], cell.part["symmetry_deg"])
                try:
                    todo = (o, turn, cell.path(o, cell.place, turn, items, PLACE_GAP_MM))
                    break
                except Stop as e:
                    blocked.append(f"X {o['x']:.0f} Y {o['y']:.0f}: {e}")
            if todo is None:
                for line in blocked:
                    print("건너뜀", line)
                return
            photo = self._one(color, items, *todo)
            if cell.air:
                return

    def _note_unknown(self, color: np.ndarray, tray: list[dict]) -> None:
        """모르는 물건은 모양과 크기를 몰라 집지 않는다. 트레이에 두고 사진만 남긴다."""
        for o in (o for o in tray if not o["known"]):
            if near(self.unknown, (o["x"], o["y"]), 15):
                continue
            self.unknown.append(o)
            path = self.cell.save(f"{self.stamp}_unknown{len(self.unknown)}", color, tray)
            align_db.add_unknown(self.job, path.relative_to(HERE).as_posix(), height_mm=o["top_mm"], reason=o["why"])
            print(f"모르는 물건: X {o['x']:.0f} Y {o['y']:.0f}, {o['why']}. 집지 않고 사진만 남깁니다")

    def _one(self, color: np.ndarray, items: list[dict], o: dict, turn: float, points: list[tuple]) -> tuple | None:
        """부품 하나. 다음 부품을 찾는 데 다시 쓸 수 있으면 마지막 사진을 돌려준다."""
        cell, part = self.cell, self.cell.part
        self.n += 1
        name = f"{self.stamp}_{self.n:02d}"
        before = cell.save(f"{name}_before", color, items)
        print(f"\n[{self.n}] {part['name_ko']} {o['deg']:.1f}° → 목표 {part['target_deg']}°, {side(turn)} 돌림")
        if cell.real:
            input("  비상정지 옆에 사람이 있고 작업대에 손이 없으면 Enter (그만하려면 Ctrl+C) > ")
        start = lap = cell.clock()
        cell.carry(points)
        if cell.air:
            print("공중 연습이 끝났습니다. 재 본 높이가 맞으면 settings.json의 checked에서 gripper_length와 air_run을 true로 바꾸세요.")
            return None
        errors, tries = [], 0
        while True:
            color, items = cell.shoot()
            now = self._placed(items, o)
            err = vision.turn_deg(part["target_deg"], now["deg"], part["symmetry_deg"])
            errors.append(round(err, 1))
            (self.retry_s if tries else self.first_s).append(cell.clock() - lap)
            lap = cell.clock()
            good = abs(err) <= part["tol_deg"]
            print(f"  확인: 오차 {err:+.1f}° {'합격' if good else '틀어짐'}")
            if good or tries >= cell.s["retry"]:
                break
            tries += 1
            print(f"  다시 맞추기 {tries}/{cell.s['retry']}번")
            cell.carry(cell.path(now, cell.place, -err, items, PLACE_GAP_MM))
        after = cell.save(f"{name}_after", color, items)
        align_db.add_result(self.job, cell.s["part"], detected_deg=o["deg"], final_deg=now["deg"], cycle_s=round(cell.clock() - start, 1),
                            photo_path=after.relative_to(HERE).as_posix(), before_path=before.relative_to(HERE).as_posix(),
                            turn_deg=round(turn, 1), tries=tries, error_log=",".join(map(str, errors)))
        if good:
            self.ok += 1
            cell.next_slot()
        else:
            self.bad += 1
            print(f"  {tries}번 다시 해도 안 맞아 통에 뺍니다")
            cell.carry(cell.path(now, cell.bin, 0.0, items, BIN_GAP_MM))
            if not cell.real:
                cell.world.clear(*cell.bin)
        # 실제 장비에서는 사람이 받침에 손을 댔으므로 새로 찍는다. 벨트를 달면 이 사진을 그대로 써서 한 번 덜 찍는다
        return None if cell.real else (color, [i for i in items if i is not now])

    def _placed(self, items: list[dict], o: dict) -> dict:
        """놓는 자리의 부품. 없으면 왜 없는지 알려 주고 멈춘다. 그리퍼 연결 신호가 없어 사진으로 못 집은 것을 안다."""
        found = near(items, self.cell.seen(self.cell.place))
        if found and found[0]["known"]:
            return found[0]
        if found:
            raise Stop(f"놓은 부품의 방향을 읽지 못했습니다: {found[0]['why']}")
        if near(items, (o["x"], o["y"]), 15):
            raise Stop("못 집었습니다. 부품이 트레이에 그대로 있습니다. 그리퍼 연결과 집는 깊이를 보세요.")
        raise Stop("놓는 자리에 부품이 없습니다. 옮기다 떨어졌는지 보세요.")

    def report(self) -> None:
        cell = self.cell
        print(f"\n합격 {self.ok}개, 빼낸 부품 {self.bad}개, 모르는 물건 {len(self.unknown)}개")
        if not self.first_s:
            return
        first, again = max(self.first_s), max(self.retry_s, default=0.0)
        tt, kind = cell.s["assembly_tt_s"], "잰 시간" if cell.real else "어림한 시간, 실제 로봇에서 다시 재야 함"
        print(f"한 번에 {first:.0f}초" + (f", 다시 맞추기 1번에 {again:.0f}초" if again else "") + f" ({kind})")
        if first > tt:
            print(f"조립 TT {tt}초 안에 한 번도 못 끝냅니다.")
        elif again:
            fit = int((tt - first) // again)
            print(f"조립 TT {tt}초면 다시 맞추기는 {fit}번까지 됩니다. 지금 설정은 {cell.s['retry']}번" + ("입니다." if fit >= cell.s["retry"] else f"이라 {first + again * cell.s['retry']:.0f}초까지 걸립니다."))


def load_settings(args: list[str]) -> tuple[dict, dict]:
    s = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
    for a in args:
        if a.startswith("part="):
            s["part"] = a[5:]
    if s["part"] not in s["parts"]:
        raise SystemExit(f"settings.json에 {s['part']}이 없습니다. 있는 부품: {', '.join(s['parts'])}")
    part = s["parts"][s["part"]]
    s.update({k: part[k] for k in ("wait_preset", "open_diameter_mm") if k in part})  # 부품마다 다르게 벌릴 수 있다
    s["belt"] = {**s.get("belt", {}), **part.get("belt", {})}
    if not 0 < part["tol_deg"] <= 10:
        raise SystemExit("허용 오차 tol_deg는 0보다 크고 10 이하여야 합니다. 크게 잡으면 틀어진 부품도 합격합니다.")
    if not -180 <= part["target_deg"] <= 180:
        raise SystemExit("목표 각도 target_deg는 -180~180이어야 합니다.")
    if not (isinstance(s["retry"], int) and 0 <= s["retry"] <= 5):
        raise SystemExit("retry는 0~5의 정수여야 합니다.")
    return s, part


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    wrong = [a for a in args if a not in ("real", "air", "detail") and not a.startswith(("part=", "seed="))]
    if wrong or ("air" in args and "real" not in args):
        raise SystemExit(f"쓸 수 없는 실행입니다: {' '.join(args)}\n{__doc__}")
    real, air = "real" in args, "air" in args
    s, part = load_settings(args)
    if part["feature"] == "box":
        raise SystemExit(f"{part['name_ko']}는 아직 line_up.py에서만 됩니다.")
    if real and not air:
        left = [k for k, done in s["checked"].items() if done is not True]
        if left:
            raise SystemExit(f"아직 확인하지 않은 것이 있어 실제로 집지 않습니다: {', '.join(left)}. README의 「실제 로봇」 순서대로 확인하고 settings.json의 checked를 true로 바꾸세요.")
    seed = next((int(a[5:]) for a in args if a.startswith("seed=")), 1)
    OUT.mkdir(exist_ok=True)
    align_db.DB_PATH = OUT / ("align.db" if real else "align_practice.db")
    align_db.init_db()
    align_db.set_part(s["part"], part["target_deg"], part["tol_deg"])
    print("실제 로봇" + (", 공중 연습" if air else "") if real else "연습 (아무것도 움직이지 않습니다)")
    cell = Cell(s, part, real, air, seed, "detail" in args)
    job = align_db.start_job(practice=not real)
    run = Run(cell, job)
    try:
        cell.open()
        run.loop()
        run.report()
    except (Stop, robot_io.SafetyError, KeyboardInterrupt) as e:
        print(f"\n멈춤: {e or '사용자가 그만뒀습니다.'}")
        if cell.holding:
            print("그리퍼가 부품을 잡고 있습니다. 그리퍼를 열지 않았습니다. 펜던트로 작업대 가까이 내린 뒤 여세요.")
        run.report()
        raise SystemExit(1) from None
    finally:
        align_db.end_job(job)
        cell.close()
    print("저장:", OUT)


if __name__ == "__main__":
    main()
