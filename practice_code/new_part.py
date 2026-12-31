"""새 부품을 사진 한 장으로 등록한다. 로봇은 움직이지 않는다. 등록하면 pick_align.py auto가 그 부품을 알아본다.

실행: python new_part.py 이름 파지번호 [같은모양각도]
      예) python new_part.py bracket 8         앞뒤가 다른 부품
          python new_part.py plate 8 180       180° 돌려도 같은 모습인 부품
준비: 로봇이 홈 자세, 작업대에 부품 하나만, 앞이 각도기 용지의 0° 화살표(사진의 흰 화살표) 쪽을 보게 놓는다. JRT GUI에 파지번호를 먼저 저장한다.
"""

import json
import math
import os
import sys

import cv2

import anypart
from pick_align import CODE, FRONT_DEG, HERE, Eye, Stop, open_camera
from part_angle import CannotMeasure, heights


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    if not 2 <= len(args) <= 3 or not all(a.isdigit() for a in args[1:]) or not args[0].isidentifier() or args[0] in ("auto", "real", "check", "over"):
        raise SystemExit(__doc__)
    name, preset, period = args[0], int(args[1]), int(args[2]) if len(args) == 3 else 360
    if not 1 <= preset <= 10 or period not in (90, 120, 180, 360):
        raise SystemExit("파지번호는 1~10, 같은모양각도는 90, 120, 180, 360 가운데 하나입니다.")
    fix = HERE / "grip_fix.json"
    eye = Eye(CODE, json.loads(fix.read_text(encoding="utf-8")) if fix.exists() else None)
    scene, camera = open_camera()
    try:
        shot = scene.capture(camera)
        if shot is None:
            raise Stop("사진을 찍지 못했습니다.")
        things = eye.find(shot[1])
        if len(things) != 1 or things[0]["edge"]:
            raise Stop(f"물건이 {len(things)}개 보이거나 사진 끝에 걸립니다. 사진 가운데에 부품 하나만 두세요.")
        t = things[0]
        body, top = heights(t["h"])
        edge = anypart.outline(t["px"], t["py"], t["h"], max(body - 16, 4))
        if not len(edge):
            raise Stop("부품 모양을 보지 못했습니다.")
        x, y = anypart.middle(t["px"], t["py"], t["h"])
        c, s = math.cos(math.radians(FRONT_DEG)), math.sin(math.radians(FRONT_DEG))  # 용지의 0° 화살표 방향
        out, z = shot[0].copy(), eye.table_z(x, y) + body
        cv2.arrowedLine(out, eye.to_pixel(x, y, z), eye.to_pixel(x + 45 * c, y + 45 * s, z), (255, 255, 255), 8, cv2.LINE_AA)
        photo = HERE / "captures" / f"new_{name}.png"
        photo.parent.mkdir(exist_ok=True)
        cv2.imencode(".png", out)[1].tofile(photo)
        if hasattr(os, "startfile"):
            os.startfile(photo)
        size = edge.max(0) - edge.min(0)
        print(f"크기 {size[0]:.0f} x {size[1]:.0f} mm, 몸통 높이 {body:.0f} mm, 맨 위 {top:.0f} mm\n사진: {photo}")
        if input("부품 앞이 흰 화살표 쪽을 똑바로 보고 있으면 y > ").strip().lower() != "y":
            raise Stop("저장하지 않았습니다. 돌려 놓고 다시 하세요.")
        dx, dy = t["px"] - x, t["py"] - y
        anypart.save_ref(name, c * dx + s * dy, -s * dx + c * dy, t["h"], preset, period)
        print(f"등록했습니다: {name}, 파지 {preset}번")
    except (Stop, CannotMeasure) as e:
        print("멈춤:", e)
        raise SystemExit(1) from None
    finally:
        camera.disconnect()


if __name__ == "__main__":
    main()
