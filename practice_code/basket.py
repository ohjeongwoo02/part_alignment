"""모르는 물건 바구니. 어디에 있고 얼마나 큰지 basket.json에 저장하고, pick_align.py가 그것을 읽어 모르는 물건을 넣는다.

실행: python basket.py            바구니를 사진으로 찾아 저장한다. 로봇은 움직이지 않는다. 작업대에 바구니만 둔다
      python basket.py flat       통 대신 자리만 정한다. 정할 자리 한가운데에 아무 부품 하나를 두고 실행한다
      python basket.py below=130 size=110x110 height=45
                                  자로 재서 정한다. 카메라를 쓰지 않는다. 용지 ② 원 가운데에서 용지 아래쪽(-90° 눈금 쪽)으로 130 mm 떨어진 곳이 바구니 가운데다
                                  size는 바구니 가로x세로, height는 높이 (mm)
      python basket.py off        바구니를 쓰지 않는다. 모르는 물건은 전처럼 건드리지 않는다
      grip=2                      모르는 물건을 잡을 JRT 파지 번호. 약하게 잡는 번호를 쓴다 (안 적으면 2)
바구니를 옮기면 다시 실행한다.
"""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

FILE = Path(__file__).resolve().parent / "basket.json"
FLAT_MM = 120.0        # flat일 때 자리의 한 변
RIM_GAP = 10.0         # 물건 바닥이 바구니 윗면(또는 쌓인 것)에서 이만큼 위에 오게 내린다
UNKNOWN_COST = 0.42    # 가장 닮은 부품과도 이만큼은 달라야 모르는 물건이다. 그 아래는 아는 부품이 잘 안 보인 것일 수 있어 버리지 않는다
TOP_MAX = 72.0         # 이보다 높은 물건은 옮기는 높이(작업대 위 89 mm)에서 손가락이 위로 지나가지 못한다


def load() -> dict | None:
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else None


def inside(b: dict, x: np.ndarray, y: np.ndarray, room: float = 0.0) -> np.ndarray:
    """점들이 바구니 네모 안에 있는가. room만큼 넓게 본다."""
    a = math.radians(b["deg"])
    dx, dy = np.asarray(x) - b["x"], np.asarray(y) - b["y"]
    u, v = math.cos(a) * dx + math.sin(a) * dy, -math.sin(a) * dx + math.cos(a) * dy
    return (np.abs(u) < b["w"] / 2 + room) & (np.abs(v) < b["d"] / 2 + room)


def holds(b: dict | None, thing: dict) -> bool:
    """이 물건이 바구니이거나 바구니에 든 것인가. 이미 치운 것이니 집지 않는다."""
    return b is not None and bool(inside(b, thing["px"], thing["py"], 8).mean() > 0.6)


def filled(b: dict, things: list[dict]) -> float:
    """바구니 윗면과 안에 쌓인 것 가운데 가장 높은 곳(작업대 기준 mm). 튀는 점은 뺀다."""
    tall = [float(np.percentile(t["h"][on], 99)) for t in things if (on := inside(b, t["px"], t["py"])).sum() > 100]
    return max([b["height"], *tall])


def corners(b: dict) -> np.ndarray:
    a = math.radians(b["deg"])
    u, v = np.array([math.cos(a), math.sin(a)]) * b["w"] / 2, np.array([-math.sin(a), math.cos(a)]) * b["d"] / 2
    return np.array([b["x"], b["y"]]) + np.array([u + v, u - v, -u - v, -u + v])


def measure(things: list[dict], flat: bool, preset: int) -> dict:
    """바구니만 찍힌 사진에서 자리와 크기를 잰다."""
    if len(things) != 1:
        raise ValueError(f"물건이 {len(things)}개 보입니다. 작업대에 {'자리를 알려 줄 부품' if flat else '바구니'} 하나만 두세요.")
    t = things[0]
    if t["edge"]:
        raise ValueError("사진 끝이나 그리퍼에 가려 다 안 보입니다. 다 보이는 곳으로 옮기세요.")
    if flat:
        return {"x": round(t["x"], 1), "y": round(t["y"], 1), "w": FLAT_MM, "d": FLAT_MM, "deg": 0.0, "height": 0.0, "preset": preset}
    (x, y), (w, d), deg = cv2.minAreaRect(np.c_[t["px"], t["py"]].astype(np.float32))
    return {"x": round(x, 1), "y": round(y, 1), "w": round(w, 1), "d": round(d, 1), "deg": round(deg, 1), "height": round(float(np.percentile(t["h"], 95)), 1), "preset": preset}


def problems(b: dict, limits, pick) -> list[str]:
    """쓰기 전에 알려 줄 것."""
    out = []
    for name, (px, py), room in (("② 놓는 자리", pick.PLACE_XY, pick.OPEN_MM / 2 + pick.JAW_T + 5),):
        if inside(b, px, py, room):
            out.append(f"{name}와 너무 가깝습니다. {room:.0f} mm 넘게 떨어뜨리세요.")
    (x0, x1), (y0, y1), _ = limits.workspace_mm
    if not (x0 + 5 < b["x"] < x1 - 5 and y0 + 5 < b["y"] < y1 - 5):
        out.append("바구니 가운데가 로봇 작업 범위 밖입니다.")
    if b["height"] > 55:
        out.append(f"높이가 {b['height']:.0f} mm입니다. 55 mm 이하로 쓰세요.")
    if b["height"] and min(b["w"], b["d"]) < 70:
        out.append(f"크기가 {b['w']:.0f} x {b['d']:.0f} mm로 작습니다. 물건이 걸릴 수 있으니 짧은 쪽이 70 mm는 되어야 합니다.")
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    grips = [a[5:] for a in args if a.startswith("grip=")]
    told = {k: v for k, _, v in (a.partition("=") for a in args) if k in ("below", "size", "height")}
    if any(a not in ("flat", "off") and a.split("=")[0] not in ("grip", "below", "size", "height") for a in args) or told and set(told) != {"below", "size", "height"} or (grips and not (grips[0].isdigit() and 1 <= int(grips[0]) <= 10)):
        raise SystemExit(__doc__)
    if "off" in args:
        FILE.unlink(missing_ok=True)
        print("바구니를 쓰지 않습니다. 모르는 물건은 건드리지 않습니다.")
        return
    import os
    import pick_align as P
    fix = P.HERE / "grip_fix.json"
    eye = P.Eye(P.CODE, json.loads(fix.read_text(encoding="utf-8")) if fix.exists() else None)
    limits = P.robot_io.load_limits(P.CODE / "D6" / "robot.json")
    if told:
        try:
            far, tall, (w, d) = float(told["below"]), float(told["height"]), map(float, told["size"].lower().split("x"))
        except ValueError:
            raise SystemExit(__doc__) from None
        a = math.radians(P.FRONT_DEG - 90)
        b = {"x": round(P.PLACE_XY[0] + far * math.cos(a), 1), "y": round(P.PLACE_XY[1] + far * math.sin(a), 1), "w": w, "d": d, "deg": round(P.FRONT_DEG, 1), "height": tall, "preset": int(grips[0]) if grips else 2}
        bad = problems(b, limits, P)
        if bad:
            print("멈춤:", " ".join(bad))
            raise SystemExit(1)
        FILE.write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"저장했습니다. 바구니 가운데 X {b['x']:.0f} Y {b['y']:.0f}, 크기 {w:.0f} x {d:.0f} mm, 높이 {tall:.0f} mm, 파지 {b['preset']}번. 바구니를 그 자리에 두세요.")
        return
    scene, camera = P.open_camera()
    try:
        shot = scene.capture(camera)
        if shot is None:
            raise ValueError("사진을 찍지 못했습니다.")
        b = measure(eye.find(shot[1]), "flat" in args, int(grips[0]) if grips else 2)
        bad = problems(b, limits, P)
        if bad:
            raise ValueError(" ".join(bad))
        out, z = shot[0].copy(), eye.table_z(b["x"], b["y"]) + b["height"]
        cv2.polylines(out, [np.array([eye.to_pixel(x, y, z) for x, y in corners(b)], np.int32)], True, (200, 60, 160), 8, cv2.LINE_AA)
        photo = P.HERE / "captures" / "basket.png"
        photo.parent.mkdir(exist_ok=True)
        cv2.imencode(".png", out)[1].tofile(photo)
        if hasattr(os, "startfile"):
            os.startfile(photo)
        print(f"바구니: 가운데 X {b['x']:.0f} Y {b['y']:.0f}, 크기 {b['w']:.0f} x {b['d']:.0f} mm, 높이 {b['height']:.0f} mm, 모르는 물건은 파지 {b['preset']}번으로 잡습니다\n사진: {photo}")
        if input("사진의 보라색 네모가 바구니와 맞으면 y > ").strip().lower() != "y":
            raise ValueError("저장하지 않았습니다.")
        FILE.write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf-8")
        print("basket.json에 저장했습니다. 이제 모르는 물건을 바구니에 넣습니다.")
    except (ValueError, P.CannotMeasure) as e:
        print("멈춤:", e)
        raise SystemExit(1) from None
    finally:
        camera.disconnect()


if __name__ == "__main__":
    main()
