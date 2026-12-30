"""시연 앱 「각도 확인」의 촬영 단계 — 놓은 자리 위에 멈춘 채 한 장 찍는다. 앱이 main 폴더에서 실행한다(직접 실행하지 않는다).

vision/1_capture_scene.py의 capture를 그대로 쓴다. vision 장면 사진은 건드리지 않는다.
결과: captures/look_color.png, captures/look_depth.tiff
"""

import builtins
import runpy
from pathlib import Path

import cv2

scene = runpy.run_path("../vision/1_capture_scene.py")
builtins.input = lambda _prompt="": "0"  # shortcut: 늘 0번 카메라를 쓴다, 카메라를 두 대 이상 물리면 번호를 넘겨받게 고친다
camera = scene["Camera"]()
if not scene["find_and_connect"](camera):
    raise SystemExit("카메라에 연결하지 못했습니다.")
try:
    shot = scene["capture"](camera)
finally:
    camera.disconnect()
if shot is None:
    raise SystemExit("사진을 찍지 못했습니다.")
Path("captures").mkdir(exist_ok=True)
cv2.imwrite("captures/look_color.png", shot[0])
cv2.imwrite("captures/look_depth.tiff", shot[1])
