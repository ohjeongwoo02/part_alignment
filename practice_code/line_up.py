"""한 줄 정렬 — 처음에 한 번 찍기 → 하나씩 집기 → 옮기면서 돌리기 → 벨트 위에 같은 방향, 같은 간격으로 놓기.

실행: python line_up.py             연습. 가짜 작업대, 연습 로봇. 아무것도 움직이지 않는다
      python line_up.py real air    실제 로봇을 100 mm 띄워 빈손으로 움직인다. 그리퍼는 움직이지 않는다
      python line_up.py real        실제로 집는다. 부품마다 Enter를 누른다
      python line_up.py real auto   실제로 집는다. 처음 한 번만 Enter를 누르고 끝까지 간다
      part=eraser                   칠판지우개 같은 네모난 물건. 크기는 사진에서 잰다
      part=oldham_disc              부품 바꾸기 (기본은 settings.json의 part)
      seed=3                        연습 장면 바꾸기
      detail                        로봇에 보내는 이동을 모두 출력
- 부품은 모두 윗면이 위로 오게, 서로 떨어져 있다고 본다
- 놓은 뒤 다시 찍지 않는다. 그래서 못 집거나 떨어뜨려도 모르고 다음 부품으로 간다. 사람이 보고 있어야 한다
- 움직이기 전에 모든 부품의 경로를 먼저 검사한다. 이동 중에는 이 프로그램으로 멈출 수 없다. 펜던트 비상정지를 누른다
결과: captures/ 폴더에 처음 사진과 align.db의 line_result 표(연습은 align_practice.db)
"""

import math
import re
import sys
from datetime import datetime

import cv2

import align
import align_db
import vision
from align import CODE, HERE, OUT, Stop, gripper_io, robot_io

JAW_WIDE_MM = gripper_io.JAW_WIDTH_MM or 14.0
JAW_THICK_MM = gripper_io.JAW_THICK_MM or 8.0
SIDE_GAP_MM = 3.0  # 네모난 물건을 집으러 내려갈 때 벌린 턱과 물건 옆면 사이 여유
FLAT_MM = 8.0  # 벨트 자리에서 이보다 낮은 것은 벨트로 보고, 높으면 부품이 남아 있다고 본다


class Line(align.Cell):
    """align.py의 셀에서 놓는 자리만 벨트 위 한 줄로 바꾼 것."""

    def __init__(self, s: dict, *rest) -> None:
        belt = s["belt"]
        (x, y), (dx, dy) = belt["first_xy_mm"], belt["step_mm"]
        self.slots = [(x + dx * i, y + dy * i) for i in range(belt["count"])]
        self.belt_h = belt["height_mm"]
        super().__init__(s, *rest)

    def on_belt(self, x: float, y: float) -> bool:
        """사진 좌표 (x, y)가 놓는 줄 위인지."""
        (ax, ay), (bx, by) = self.seen(self.slots[0]), self.seen(self.slots[-1])
        long2 = (bx - ax) ** 2 + (by - ay) ** 2
        t = min(1.0, max(0.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / long2)) if long2 else 0.0
        return math.dist((x, y), (ax + t * (bx - ax), ay + t * (by - ay))) < align.SPOT_MM

    def base_mm(self, x: float, y: float) -> float:
        return self.belt_h if self.on_belt(x, y) else self.s["tray_thick_mm"]

    # ---------- 네모난 물건 ----------

    def path(self, item: dict, to: tuple[float, float], turn: float, items: list[dict], gap: float) -> list[tuple]:
        return self.box_path(item, to, turn, items, gap) if self.part["feature"] == "box" else super().path(item, to, turn, items, gap)

    def box_path(self, item: dict, to: tuple[float, float], turn: float, items: list[dict], gap: float) -> list[tuple]:
        """턱 하나는 긴 옆면 한쪽, 둘은 반대쪽에 닿게 잡는다.

        세 턱은 가운데에서 같은 거리로 함께 오므라든다. 그래서 물건 가운데를 그리퍼 가운데에 두면 잡으면서 한쪽으로 밀린다.
        세 턱이 동시에 닿도록 그리퍼 가운데를 그만큼 비켜서 내려간다.
        """
        long, wide, half = item["long_mm"], item["wide_mm"], self.s["open_diameter_mm"] / 2
        s60 = math.sin(math.radians(60))
        r = (wide + JAW_WIDE_MM / 2 * s60) / 1.5  # 세 턱이 옆면에 동시에 닿을 때 가운데에서 턱까지
        if (half - r) / 2 < SIDE_GAP_MM:
            raise Stop(f"폭 {wide:.0f} mm는 벌린 턱({half * 2:.0f} mm)에 비해 넓습니다.")
        if r < (gripper_io.JAW_CLOSED_DIAMETER_MM or 35.0) / 2 + 2:
            raise Stop(f"폭 {wide:.0f} mm는 다 닫아도 잡히지 않습니다.")
        if long / 2 < r * s60 + JAW_WIDE_MM / 4:
            raise Stop(f"{long:.0f} x {wide:.0f} mm는 길이가 짧아 턱 두 개가 같은 옆면에 닿지 않습니다.")
        depth = min(self.part["grip_depth_mm"], item["top_mm"] - align.FLOOR_GAP_MM)
        if depth < 8:
            raise Stop(f"높이 {item['top_mm']:.0f} mm는 얇아서 잡을 수 없습니다.")
        up = item["top_mm"] - depth

        home_rz, jaw0 = self.limits.home_pose.rotation_deg[2], jaw_offset_deg()
        # 턱 하나가 짧은 변 방향과 나란하면 된다. 그런 손목 각도는 60°마다 있다. 집을 때와 놓을 때가 홈 각도에서 가장 덜 벗어나는 것을 고른다
        middle = item["deg"] + 90 + turn / 2 - jaw0
        rz_pick = home_rz + (middle - home_rz + 30) % 60 - 30 - turn / 2
        rz_place = rz_pick + turn
        for rz in (rz_pick, rz_place):
            if not align.WRIST_DEG[0] <= rz <= align.WRIST_DEG[1]:
                raise Stop(f"손목 각도 {rz:.0f}°가 범위 밖입니다.")
        # 어느 턱이 혼자 닿는 턱인지: 짧은 변 방향(긴 변 + 90° 또는 - 90°)과 나란한 턱
        alone = min((rz_pick + jaw0 + 120 * k for k in range(3)), key=lambda a: abs(vision.turn_deg(a, item["deg"] + 90, 180)))
        shift = r - wide / 2

        def center(x: float, y: float, a: float) -> tuple[float, float]:
            return x - shift * math.cos(math.radians(a)), y - shift * math.sin(math.radians(a))

        spot = self.seen(to)
        pick, place = center(item["x"], item["y"], alone), center(*spot, alone + turn)
        others = [o for o in items if o is not item]
        for where, (cx, cy), rz in (("집을 자리", pick, rz_pick), ("놓을 자리", place, rz_place)):
            for k in range(3):
                a = math.radians(rz + jaw0 + 120 * k)
                jaw = (cx + (half + JAW_THICK_MM / 2) * math.cos(a), cy + (half + JAW_THICK_MM / 2) * math.sin(a))
                if any(far(jaw, o) < math.hypot(JAW_THICK_MM, JAW_WIDE_MM) / 2 + align.JAW_GAP_MM for o in others):
                    raise Stop(f"{where} 옆 물건이 가까워 벌린 턱이 닿습니다. 사이를 더 벌리세요.")
        placed = {**item, "x": spot[0], "y": spot[1], "deg": item["deg"] + turn}
        if any(overlap(placed, o, 5.0) for o in others):
            raise Stop("놓을 자리에 다른 물건이 걸립니다. 물건을 놓는 줄에서 더 떨어뜨리세요.")

        lift, (rx, ry, _) = align.AIR_MM if self.air else 0.0, self.limits.tool_rotation_deg
        z_pick = self.cam.table_z(item["x"], item["y"]) + self.base_mm(item["x"], item["y"]) + up + lift
        z_place = self.cam.table_z(*spot) + self.base_mm(*spot) + up + gap + lift
        dx, dy = self.offset
        return self.route(robot_io.Pose(pick[0] + dx, pick[1] + dy, z_pick, (rx, ry, rz_pick)),
                          robot_io.Pose(place[0] + dx, place[1] + dy, z_place, (rx, ry, rz_place)), up, items)

    def plan(self, items: list[dict]) -> list[dict]:
        """어느 부품을 어느 칸에 어떤 경로로 놓을지 모두 정한다. 로봇은 움직이지 않는다."""
        if any(o["top_mm"] > FLAT_MM for o in items if self.on_belt(o["x"], o["y"])):
            raise Stop("벨트 위 놓을 자리에 물건이 있습니다. 치우고 다시 실행하세요.")
        tray = [o for o in items if not self.on_belt(o["x"], o["y"])]
        blocks = list(tray)  # 턱이 닿으면 안 되는 물건. 못 집어 남을 수도 있으니 집은 부품도 빼지 않는다
        jobs = []
        for o in tray:
            where = f"X {o['x']:.0f} Y {o['y']:.0f}"
            if not o["known"]:
                print(f"건너뜀 {where}: 모르는 물건 ({o['why']})")
                continue
            if len(jobs) == len(self.slots):
                print(f"남김 {where}: 벨트 {len(self.slots)}칸이 다 찼습니다")
                continue
            to = self.slots[len(jobs)]
            turn = vision.turn_deg(o["deg"], self.part["target_deg"], self.part["symmetry_deg"])
            try:
                points = self.path(o, to, turn, blocks, align.PLACE_GAP_MM)
            except Stop as e:
                print(f"건너뜀 {where}: {e}")
                continue
            jobs.append({"slot": len(jobs) + 1, "item": o, "to": to, "turn": turn, "points": points})
            x, y = self.seen(to)
            blocks.append({**o, "x": x, "y": y, "deg": self.part["target_deg"]})
        for a, b in zip(jobs, jobs[1:]):
            b["points"].insert(0, self._between(a["points"][-1][1], b["points"][0][1]))
        return jobs

    def _between(self, a, b) -> tuple:
        """놓은 곳과 다음 부품 사이에서 손목을 홈 각도로 되돌린다. 바로 가면 손목이 한 번에 180° 가까이 돌아 어느 쪽으로 돌지 알 수 없다."""
        rx, ry, _ = self.limits.tool_rotation_deg
        pose = robot_io.Pose((a.x_mm + b.x_mm) / 2, (a.y_mm + b.y_mm) / 2, max(a.z_mm, b.z_mm), (rx, ry, self.limits.home_pose.rotation_deg[2]))
        try:
            robot_io.check_pose(self.limits, pose, self.s["travel_mm_s"])
        except robot_io.SafetyError as e:
            raise Stop(f"다음 부품으로 가는 길: {e}") from None
        return "다음 부품으로", pose, self.s["travel_mm_s"]

    def do(self, job: dict) -> None:
        """부품 하나를 집어 벨트에 놓고 올라온다. 홈에는 들르지 않는다."""
        for name, pose, speed in job["points"]:
            self._move(pose, speed)
            if name in ("집기", "놓기"):
                if self.air and self.real and job["slot"] == 1:
                    up = pose.z_mm - self.cam.table_z(*self.seen((pose.x_mm, pose.y_mm)))
                    input(f"  [{name}] 손가락 끝에서 작업대까지 {up:.0f} mm여야 합니다. 자로 재고, 손을 뺀 뒤 Enter > ")
                self._hand(close=name == "집기")


def jaw_offset_deg() -> float:
    """첫 턱이 도구 X축에서 돌아간 각도. 조가 재서 code/D7/2_move_path.py에 넣은 값을 읽는다."""
    text = (CODE / "D7" / "2_move_path.py").read_text(encoding="utf-8")
    found = re.search(r"^JAW_OFFSET_FROM_TOOL_X_DEG\s*=\s*(-?[\d.]+)", text, re.M)
    if not found:
        raise Stop("code/D7/2_move_path.py에서 JAW_OFFSET_FROM_TOOL_X_DEG를 찾지 못했습니다.")
    return float(found[1])


def far(p: tuple[float, float], o: dict) -> float:
    """점 p에서 물건 o까지 거리(mm). 안쪽이면 0."""
    dx, dy = p[0] - o["x"], p[1] - o["y"]
    if "long_mm" not in o:
        return max(0.0, math.hypot(dx, dy) - o["half_mm"])
    c, s = math.cos(math.radians(o["deg"])), math.sin(math.radians(o["deg"]))
    return math.hypot(max(0.0, abs(c * dx + s * dy) - o["long_mm"] / 2), max(0.0, abs(-s * dx + c * dy) - o["wide_mm"] / 2))


def overlap(a: dict, b: dict, gap: float) -> bool:
    """두 물건을 gap만큼 부풀렸을 때 겹치는지. 네모가 아니면 half_mm 크기의 정사각형으로 본다."""
    def rect(o: dict, more: float) -> tuple:
        size = (o["long_mm"], o["wide_mm"]) if "long_mm" in o else (o["half_mm"] * 2,) * 2
        return (o["x"], o["y"]), (size[0] + more, size[1] + more), o["deg"] or 0.0
    return cv2.rotatedRectangleIntersection(rect(a, gap * 2), rect(b, 0.0))[0] != cv2.INTERSECT_NONE


def check_belt(s: dict) -> None:
    b = s["belt"]
    if not b:
        raise SystemExit("settings.json에 belt가 없습니다. 새 settings.json을 쓰세요.")
    if not (isinstance(b["count"], int) and b["count"] >= 1):
        raise SystemExit("belt의 count는 1 이상의 정수여야 합니다.")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    real, air, auto = "real" in args, "air" in args, "auto" in args
    wrong = [a for a in args if a not in ("real", "air", "auto", "detail") and not a.startswith(("part=", "seed="))]
    if wrong or ((air or auto) and not real) or (air and auto):
        raise SystemExit(f"쓸 수 없는 실행입니다: {' '.join(args)}\n{__doc__}")
    s, part = align.load_settings(args)
    check_belt(s)
    if real and not air:
        left = [k for k, done in s["checked"].items() if done is not True and not (k == "open_diameter" and "open_diameter_mm" in part)]
        if left:
            raise SystemExit(f"아직 확인하지 않은 것이 있어 실제로 집지 않습니다: {', '.join(left)}. README의 「실제 로봇」 순서대로 확인하고 settings.json의 checked를 true로 바꾸세요.")
    seed = next((int(a[5:]) for a in args if a.startswith("seed=")), 1)
    OUT.mkdir(exist_ok=True)
    align_db.DB_PATH = OUT / ("align.db" if real else "align_practice.db")
    align_db.init_db()
    align_db.set_part(s["part"], part["target_deg"], part["tol_deg"])
    print("실제 로봇" + (", 공중 연습" if air else "") if real else "연습 (아무것도 움직이지 않습니다)")

    cell, done, times = Line(s, part, real, air, seed, "detail" in args), 0, []
    job_id = align_db.start_job(practice=not real)
    try:
        cell.open()
        color, items = cell.shoot()
        photo = cell.save(f"{datetime.now():%m%d_%H%M%S}_line", color, items)
        jobs = cell.plan(items)
        if not jobs:
            raise Stop("옮길 부품이 없습니다.")
        print(f"\n{part['name_ko']} {len(jobs)}개를 목표 {part['target_deg']}°로 놓습니다")
        for j in jobs:
            print(f"  {j['slot']}번 칸 ← X {j['item']['x']:.0f} Y {j['item']['y']:.0f}, {j['item']['deg']:.1f}° → {align.side(j['turn'])} 돌림"
                  + (f"  (잰 크기 {j['item']['long_mm']:.0f} x {j['item']['wide_mm']:.0f} x {j['item']['top_mm']:.0f} mm)" if "long_mm" in j["item"] else ""))
        if not air:
            cell._hand(close=False)
        for j in jobs:
            if real and (not auto or j["slot"] == 1):
                input(f"\n[{j['slot']}번 칸] 비상정지 옆에 사람이 있고 작업대에 손이 없으면 Enter (그만하려면 Ctrl+C) > ")
            start = cell.clock()
            cell.do(j)
            times.append(cell.clock() - start)
            done += 1
            print(f"  {j['slot']}번 칸에 놓음 ({times[-1]:.0f}초)")
            if not air:
                o = j["item"]
                align_db.add_line(job_id, s["part"], slot=j["slot"], detected_deg=o["deg"], turn_deg=round(j["turn"], 2),
                                  pick_x=round(o["x"], 1), pick_y=round(o["y"], 1), place_x=j["to"][0], place_y=j["to"][1],
                                  cycle_s=round(times[-1], 1), before_path=photo.relative_to(HERE).as_posix())
        cell.home()
        if air:
            print("\n공중 연습이 끝났습니다. 재 본 높이가 맞으면 settings.json의 checked에서 gripper_length와 air_run을 true로 바꾸세요.")
        else:
            print(f"\n{done}개를 놓았습니다. 1개에 평균 {sum(times) / done:.0f}초" + ("" if real else " (어림한 시간)"))
            if real:
                print("제대로 놓였는지는 재지 않았습니다. 눈으로 보세요.")
    except (Stop, robot_io.SafetyError, KeyboardInterrupt) as e:
        print(f"\n멈춤: {e or '사용자가 그만뒀습니다.'}  ({done}개 놓음)")
        if cell.holding:
            print("그리퍼가 부품을 잡고 있을 수 있습니다. 그리퍼를 열지 않았습니다. 펜던트로 작업대 가까이 내린 뒤 여세요.")
        elif done:
            print("로봇이 홈이 아닌 곳에 있습니다. 9_app.py의 「촬영 대기 자세로 보내기」로 보내세요.")
        raise SystemExit(1) from None
    finally:
        align_db.end_job(job_id)
        cell.close()
    print("저장:", OUT)


if __name__ == "__main__":
    main()
