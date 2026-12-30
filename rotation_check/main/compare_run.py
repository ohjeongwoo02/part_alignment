"""각도 비교 화면(app/compare.html) — 커플링 사진 한 장을 여러 방법으로 재서 지금 각도, 돌릴 각도, 걸린 시간을 나란히 보여 준다. 로봇은 움직이지 않는다.

- 목표는 홈이 TARGET_DEG(각도기 눈금)를 향한 상태다. 홈은 180° 돌려도 같으므로 지금 각도는 0~180°, 돌릴 각도는 -90~90°로 적는다(+가 반시계)
- 방법마다 기준 사진에서 얼마나 돌았는지를 재고, 기준 사진의 홈 방향을 더해 지금 각도로 바꾼다. 기준 사진을 90°에서 조금 틀어 놓아도 결과가 밀리지 않는다
- 기준 사진의 홈 방향은 좌우 대칭축으로 잰다(tray_angle.register). 이 값의 오차는 모든 방법에 똑같이 들어간다
앱(rotation_check_app.py)이 부른다. 단독 실행: python compare_run.py   가상 커플링으로 자체 점검한다
결과: results/coupling_compare.csv(실제 장비만), captures/compare_now.png, 기준 사진 captures/compare/coupling_ref.npz
"""

import csv
import math
import time
from datetime import datetime

import cv2
import numpy as np

import compare_angle as ca
import tray_angle as ta

TARGET_DEG = 90.0  # 놓아야 하는 홈 방향(각도기 눈금)
PERIOD = 180.0
GROOVE_R_MM = np.arange(11, 17, 0.5)  # 홈을 찾을 때 읽는 원. 커플링 반지름 20, 가운데 구멍 4
GROOVE_MM = 4.0  # 윗면보다 이만큼 낮아야 홈으로 본다(실제 깊이 8~10)
REF_SEEN_MIN = 0.9  # 기준 사진은 윗면이 이만큼 보여야 한다. 홈 벽이 바닥을 가린 사진은 0.7 아래였고, 그런 기준은 모든 결과를 1° 넘게 밀거나 못 재게 한다
REPEAT = 5
MINE = "포인트클라우드 기준면(지금 앱)"
FAKE_TABLE_Z = -119.0


def one_part(depth: np.ndarray, k: dict, t: np.ndarray) -> tuple[dict, dict]:
    """(장면, 커플링). 하나만 온전히 보여야 한다."""
    scene = ta.find_parts(depth, k, t)
    if len(scene["parts"]) != 1:
        raise SystemExit(f"물체가 {len(scene['parts'])}개 보입니다. 커플링 하나만 두고 다시 찍으세요.")
    part = scene["parts"][0]
    if part["why"]:
        raise SystemExit(f"{part['why']}. 사진 가운데로 옮기고 다시 찍으세요.")
    body = ca.trim(part["low"], ca.CUT * part["top"])
    if body is None:
        raise SystemExit("커플링 윗부분을 찾지 못했습니다.")
    return scene, part | body


def find_groove(part: dict) -> tuple[int, int]:
    """홈 바닥의 한 칸(x, y). 둘레에서 가장 낮은 방향을 찾는다."""
    high = ca.read_rings(part["h"], part["c"], GROOVE_R_MM)
    seen = ca.read_rings(part["seen"], part["c"], GROOVE_R_MM) > 0.99
    around = np.where(seen, high, np.nan)
    line = np.array([np.nanmean(around[:, i]) if seen[:, i].mean() > 0.7 else np.inf for i in range(ca.STEPS)])
    wide = np.max([np.roll(line, n) for n in range(-10, 11)], axis=0)  # ±5° 안이 모두 낮은 곳. 튀는 점 하나를 홈으로 보지 않는다
    i = int(wide.argmin())
    if not np.isfinite(wide[i]) or np.median(line[np.isfinite(line)]) - wide[i] < GROOVE_MM:
        raise SystemExit("홈을 찾지 못했습니다. 홈이 있는 면이 위로 오게 놓고 다시 찍으세요.")
    a, r = 2 * math.pi * i / ca.STEPS, 14 / ca.GRID
    return round(part["c"][0] + r * math.cos(a)), round(part["c"][1] + r * math.sin(a))


def prepare(part: dict) -> dict:
    """기준 사진에서 방법마다 미리 계산할 것과 홈 방향."""
    if (ca.read_rings(part["seen"], part["c"], np.arange(5, 18.5, 0.5)) > 0.99).mean() < REF_SEEN_MIN:
        raise SystemExit("홈 벽에 가려 홈 안이 다 보이지 않습니다. 기준은 카메라 바로 아래(사진 가운데)에 놓고 찍으세요.")
    x, y = find_groove(part)
    try:
        reg = ta.register(part, x, y)
        half = round(5 / ca.GRID)
        ready = ca.ready_all(part | {"box": (x - half, y - half, x + half, y + half)})
    except ValueError as e:
        raise SystemExit(f"기준으로 쓸 수 없는 사진입니다. {e}") from None
    if abs(reg["period"] - PERIOD) > 1:
        raise SystemExit("홈의 양쪽이 모두 보이지 않습니다. 사진 가운데로 옮기고 다시 찍으세요.")
    ready.pop("긴 변(예전 지우개)")  # 둥근 부품은 긴 변이 없어 늘 못 잰다
    return {"reg": reg, "states": ready, "now": ta.shown(reg["dir"]) % PERIOD}


def measure_all(ref: dict, part: dict, true: float | None) -> list[dict]:
    """방법마다 {name, now, turn, ms, err, why}. now와 true는 각도기 눈금."""
    got, ms = ca.timed(lambda: ta.measure(ref["reg"], part), REPEAT)
    raw = [(MINE, None if got["deg"] is None else ta.shown(got["deg"]), ms, got["why"])]
    for r in ca.compare(ref["states"], part, PERIOD, None, REPEAT):
        raw.append((r["name"], None if r["deg"] is None else ref["now"] + r["deg"], r["ms"], "" if r["deg"] is not None else "각도를 정하지 못했습니다"))
    return [{
        "name": name, "ms": ms, "why": why, "now": None if now is None else now % PERIOD, "turn": None if now is None else ta.wrap(TARGET_DEG - now, PERIOD),
        "err": None if now is None or true is None else ta.wrap(now - true, PERIOD),
    } for name, now, ms, why in raw]


def stats(shots: list[dict]) -> list[dict]:
    """방법마다 {name, n, miss, mean, max, ms}. 오차는 실제 각도를 아는 사진만으로 낸다."""
    out = {}
    for r in (r for s in shots for r in s["rows"]):
        out.setdefault(r["name"], []).append(r)
    done = []
    for name, rows in out.items():
        errs = [abs(r["err"]) for r in rows if r["err"] is not None]
        done.append({"name": name, "n": len(rows), "miss": sum(r["now"] is None for r in rows), "mean": float(np.mean(errs)) if errs else None, "max": max(errs, default=None), "ms": float(np.median([r["ms"] for r in rows]))})
    return done


class Compare:
    def __init__(self, app) -> None:
        self.app, self.ref, self.last = app, None, None
        self.shots: list[dict] = []  # 지금 기준으로 찍은 것들. 위치별 정확도를 낸다
        self.folder = app.root / "main" / "captures"
        self.ref_path = self.folder / "compare" / "coupling_ref.npz"
        self.rng = np.random.default_rng()

    def state(self, _body: dict) -> dict:
        note = ""
        if self.ref is None and self.app.real and self.ref_path.exists():
            try:
                with np.load(self.ref_path) as f:
                    self.ref = prepare(one_part(f["depth"], *self.app._camera())[1]) | {"at": str(f["at"])}
            except (SystemExit, OSError, ValueError, KeyError) as e:
                note = f"저장한 기준 사진을 쓸 수 없습니다. 다시 찍으세요. ({e})"
        return {"ok": True, "real": self.app.real, "target": TARGET_DEG, "ref": self.ref and {"now": self.ref["now"], "at": self.ref["at"]}, "last": self.last, "shots": self.shots, "stats": stats(self.shots), "note": note, "mine": MINE}

    def _photo(self, deg: float, x: float = 300.0, y: float = -165.0) -> tuple[np.ndarray, np.ndarray, float]:
        """(컬러, 깊이, 촬영 시간 s). 연습은 홈이 deg(각도기 눈금)인 가상 커플링을 찍는다."""
        why = self.app._wait_pose_problem()
        if why:
            raise SystemExit(why)
        k, t = self.app._camera()
        start = time.perf_counter()
        if self.app.real:
            color, depth = self.app.tray._photo(t)
        else:
            color, depth = ta.fake_shot("디스크", [(x, y, deg - ta.SHOW_DEG)], k, t, FAKE_TABLE_Z, self.rng)
        return color, depth, time.perf_counter() - start

    def shoot_ref(self, _body: dict) -> dict:
        """놓아야 하는 상태(홈 90°)를 찍어 기준으로 삼는다. 실패하면 전에 쓰던 기준이 남는다."""
        _, depth, _ = self._photo(TARGET_DEG)
        at = datetime.now().strftime("%Y-%m-%d %H:%M")
        self.ref, self.last = prepare(one_part(depth, *self.app._camera())[1]) | {"at": at}, None
        self.shots = []
        if self.app.real:
            self.ref_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.ref_path, depth=depth, at=at)
        return self.state({})

    def shoot(self, body: dict) -> dict:
        """지금 상태를 한 장 찍어 모든 방법으로 잰다."""
        true = body.get("true")
        if true is not None and (isinstance(true, bool) or not isinstance(true, (int, float)) or not math.isfinite(true)):
            raise SystemExit("각도기로 읽은 각도는 숫자로 넣으세요.")
        self.state({})
        if self.ref is None:
            raise SystemExit("먼저 놓아야 하는 상태(홈 90°)를 찍으세요.")
        if not self.app.real:
            true = float(self.rng.uniform(0, 180))
        self.last = None
        color, depth, shot_s = self._photo(true, self.rng.uniform(250, 330), self.rng.uniform(-250, 30))
        start = time.perf_counter()
        scene, part = one_part(depth, *self.app._camera())
        find_s = time.perf_counter() - start
        rows = measure_all(self.ref, part, true)
        self._draw(color, scene, part, rows[0])
        at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if self.app.real:
            self._log(at, rows, part["mid"], true, shot_s, find_s)
        self.last = {"at": at, "rows": rows, "true": None if true is None else true % PERIOD, "shot_s": shot_s, "find_s": find_s}
        self.shots.append({"x": float(part["mid"][0]), "y": float(part["mid"][1]), "true": self.last["true"], "rows": [{n: r[n] for n in ("name", "now", "err", "ms")} for r in rows]})
        return self.state({})

    def _draw(self, color, scene: dict, part: dict, mine: dict) -> None:
        """지금 홈 방향(노란 화살표)과 목표 방향(초록 선)을 사진에 그린다."""
        x, y = part["mid"]
        a = math.radians(TARGET_DEG - ta.SHOW_DEG)
        ends = [ta.to_pixel(scene, x + s * 45 * math.cos(a), y + s * 45 * math.sin(a), part["top"]) for s in (-1, 1)]
        out = color.copy()
        cv2.line(out, *ends, (0, 200, 0), 5, cv2.LINE_AA)
        out = ta.draw(out, scene, [{"x_mm": x, "y_mm": y, "deg": None if mine["now"] is None else mine["now"] - ta.SHOW_DEG, "why": mine["why"]}])
        self.folder.mkdir(exist_ok=True)
        cv2.imencode(".png", out)[1].tofile(self.folder / "compare_now.png")

    def _log(self, at: str, rows: list[dict], mid, true, shot_s: float, find_s: float) -> None:
        path = self.app.root / "results" / "coupling_compare.csv"
        path.parent.mkdir(exist_ok=True)
        fresh, num = not path.exists(), lambda v, n=2: "" if v is None else round(v, n)
        with path.open("a", newline="", encoding="utf-8-sig" if fresh else "utf-8") as f:
            w = csv.writer(f)
            if fresh:
                w.writerow(["시각", "X_mm", "Y_mm", "방법", "지금 각도_deg", "돌릴 각도_deg", "각도기로 읽은 각도_deg", "오차_deg", "계산_ms", "촬영_s", "부품 찾기_s", "이유"])
            w.writerows([at, num(mid[0], 1), num(mid[1], 1), r["name"], num(r["now"]), num(r["turn"]), num(true), num(r["err"]), num(r["ms"], 3), num(shot_s), num(find_s), r["why"]] for r in rows)


def main() -> None:
    import json
    import sys
    from pathlib import Path

    sys.stdout.reconfigure(encoding="utf-8")
    robot, rng = Path(__file__).resolve().parent.parent / "robot", np.random.default_rng(4)
    k, t = (json.loads((robot / n).read_text(encoding="utf-8")) for n in ("intrinsics.json", "T_base_cam.json"))
    t, errs = np.array(t["T_base_cam"]), {}
    shot = lambda deg, x, y: one_part(ta.fake_shot("디스크", [(x, y, deg - ta.SHOW_DEG)], k, t, FAKE_TABLE_Z, rng)[1], k, t)[1]
    ref = prepare(shot(93.0, 300, -165))  # 기준을 3° 틀어 놓아도 지금 각도가 밀리지 않아야 한다
    assert abs(ref["now"] - 93) < 1, ref["now"]
    try:
        prepare(shot(90.0, 250, -20))
        raise AssertionError("홈이 가려진 기준을 받았다")
    except SystemExit:
        pass
    for true in rng.uniform(0, 180, 8):
        for r in measure_all(ref, shot(true, 300 + rng.uniform(-15, 15), -165 + rng.uniform(-15, 15)), true):
            assert r["now"] is None or abs(ta.wrap(r["now"] + r["turn"] - TARGET_DEG, PERIOD)) < 1e-6
            errs.setdefault(r["name"], []).append((None if r["err"] is None else abs(r["err"]), r["ms"]))
    for name, got in errs.items():
        ok = [e for e, _ in got if e is not None]
        print(f"{ca.pad(name, 34)}평균 오차 {np.mean(ok):6.2f}°  최대 {max(ok):6.2f}°  못 잼 {len(got) - len(ok)}/{len(got)}  계산 {np.median([m for _, m in got]):7.2f} ms")
    assert all(e is not None and e < 1.5 for e, _ in errs[MINE]), errs[MINE]
    got = stats([{"rows": [{"name": "a", "now": 1.0, "err": -2.0, "ms": 1.0}]}, {"rows": [{"name": "a", "now": None, "err": None, "ms": 3.0}]}, {"rows": [{"name": "a", "now": 5.0, "err": 1.0, "ms": 5.0}]}])
    assert got == [{"name": "a", "n": 3, "miss": 1, "mean": 1.5, "max": 2.0, "ms": 3.0}], got
    print("통과")


if __name__ == "__main__":
    main()
