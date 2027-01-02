"""작업 이력 — 정렬할 때마다 남긴 tray_angles.csv(부품마다 한 줄)와 tray_times.csv(단계마다 한 줄)를 읽어 「관리」 화면에 줄 표로 만든다.

사진만 찍은 줄은 뺀다. 두 파일은 시각으로 잇는다. 예전 기록은 두 파일의 시각이 1초 다를 수 있다.
"""

import csv
import re
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

FILES, TIME = ("tray_angles.csv", "tray_times.csv"), "%Y-%m-%d %H:%M:%S"
RUN_STEP = "로봇과 그리퍼 연결"  # 이 단계가 있으면 로봇이 움직인 기록이다


def photo_path(main_dir: Path, stamp: str) -> Path | None:
    return main_dir / "captures" / "work" / f"{stamp}.jpg" if re.fullmatch(r"\d{8}_\d{6}", stamp) else None


def _short(time: str) -> str:
    return re.sub(r"[-:]", "", time).replace(" ", "_")


def keep_photo(main_dir: Path, time: str, source: Path) -> None:
    """이 작업의 사진을 남긴다. 사진이 없어도 작업은 그대로 끝난다."""
    if not source.exists():
        return
    image, path = cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_COLOR), photo_path(main_dir, _short(time))
    if image is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(path)


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _num(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def read(main_dir: Path, tol: float) -> dict:
    """새것부터. result는 ok(양품), bad(방향 불량), other(모르는 물건), unseen(놓았지만 확인 못 함), fail(옮기지 못함)이다."""
    runs, detail, steps = {}, {}, _rows(main_dir / FILES[1])
    for time in {r["시각"] for r in steps if r["단계"].startswith(RUN_STEP)}:
        mine = [r for r in steps if r["시각"] == time]
        start = next(i for i, r in enumerate(mine) if r["단계"].startswith(RUN_STEP))
        detail[time] = [[r["단계"], _num(r["걸린 시간_s"]) or 0.0] for r in mine]
        runs[time] = sum(_num(r["걸린 시간_s"]) or 0.0 for r in mine[start:])
    out = []
    for r in _rows(main_dir / FILES[0]):
        time = r["시각"]
        if time not in runs:
            time = (datetime.strptime(time, TIME) + timedelta(seconds=1)).strftime(TIME)
        if time not in runs:
            continue
        off, first, goal, slot = _num(r["각도 차이_deg"]), _num(r["특이점 각도_deg"]), _num(r["놓을 각도_deg"]), r["놓은 칸"]
        result = "other" if slot == "보관할 곳" else "fail" if not slot else "unseen" if off is None else "ok" if abs(off) <= tol else "bad"
        turn = None if first is None or goal is None or not slot else (goal - first + 180) % 360 - 180
        photo = photo_path(main_dir, _short(r["시각"]))
        out.append({"time": r["시각"], "name": r["등록 이름"], "turn": turn, "first": first, "last": _num(r["놓은 뒤 각도_deg"]), "off": off, "dist": _num(r["위치 차이_mm"]), "result": result, "why": r["이유"], "run": time, "n": r["번호"], "x": _num(r["x_mm"]), "y": _num(r["y_mm"]), "score": _num(r["일치 점수"]), "where": r["찍은 자리"], "slot": slot, "goal": goal,
                    "redo": sum(name.startswith(f"{r['번호']}번: 다시 맞추기") for name, _ in detail[time]),
                    "photo": _short(r["시각"]) if photo and photo.exists() else ""})
    for r in out:  # 한 번에 여럿 옮겼으면 옮긴 개수로 나눈다
        r["s"] = runs[r["run"]] / max(1, sum(q["run"] == r["run"] and q["result"] != "fail" for q in out))
        r["s"] = round(r["s"], 2)
    return {"ok": True, "tol": tol, "rows": out[::-1], "steps": detail}


def clear(main_dir: Path, body: dict) -> dict:
    """화면의 기록을 비운다. 파일은 지우지 않고 이름 뒤에 시각을 붙여 남긴다."""
    if body.get("confirm") is not True:
        raise SystemExit("확인이 빠졌습니다. 기록은 그대로입니다.")
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    for name in FILES:
        path = main_dir / name
        if path.exists():
            path.rename(path.with_name(f"{path.stem}_{now}.csv"))
    return {"ok": True}
