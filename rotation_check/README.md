# 회전 각도 확인

물체(지우개)를 원하는 각도로 돌려 놓은 뒤, 손목 카메라로 바로 위에서 찍어 **실제로 그 각도로 놓였는지** 확인한다.

장비: HCR-3A, JRT JEGK-4276P 그리퍼, Mech-Eye NANO-GL(손목 장착)

## 주요 파일

| 파일 | 하는 일 |
|---|---|
| `main/rotation_check_app.py` | **실행 파일.** 촬영 → 돌려 놓기 → 다시 촬영 → 각도 오차 기록 (원래 이름 `9_app.py`) |
| `main/angle_check.py` | 깊이 사진에서 물체의 긴 변 각도를 잰다 (로봇 base X축 기준) |
| `main/pick_engine.py` | 집기·회전·놓기 경로를 만들고 검사한 뒤 실행한다 |
| `main/app/angle.html` | 각도 확인 화면 |

## 폴더

| 폴더 | 내용 | 원본 실습 폴더 |
|---|---|---|
| `main` | 실행 앱, 각도 측정, 경로 만들기와 실행 | D9 |
| `vision` | 카메라 촬영, 물체 검출 | D5 |
| `robot` | 카메라 → 로봇 좌표 변환, 로봇 통신, 안전 검사 | D6 |
| `motion` | 이동 경로, 놓을 자리 | D7 |
| `gripper` | 그리퍼 여닫기, 집기 전 검사 | D8 |
| `common` | 함께 쓰는 로봇 모델과 계산 | D3 |

코드가 폴더 이름으로 서로를 찾으므로, 이름을 바꾸려면 코드 속 경로도 함께 고쳐야 한다.

## 설치

Python 3.11, Windows에서 확인했다.

```
pip install -r requirements.txt
```

## 저장소에 없는 파일

장비마다 값이 다르거나 용량이 커서 올리지 않았다. 팀에서 따로 받아 넣거나 새로 만든다.

| 파일 | 만드는 방법 |
|---|---|
| `vision/model.pt` | 물체 검출 모델 (176 MB, GitHub 한도 100 MB 초과). 따로 받는다 |
| `robot/robot.json` | `robot_template.json`을 복사해 로봇 IP, 작업 범위, 그리퍼 길이를 채운다 |
| `robot/intrinsics.json` | robot에서 `python 1_save_intrinsics.py` |
| `robot/eye_in_hand.json` | robot에서 `python 0_handeye.py real` |
| `vision/captures/floor_depth.tiff` | 작업대를 비우고 vision에서 `python 1_capture_scene.py new` |
| `robot/T_base_cam.json` | 로봇을 촬영 자세에 두고 robot에서 `python 1_save_home.py real` |
| `motion/place.json` | motion에서 `python 1_save_place.py class` |
| `robot/offset.json` | 위치 보정값. 없으면 보정 없이 움직인다 |

## 실행

```
cd main
python readiness.py real              # 필요한 파일이 다 있는지 점검 (로봇은 움직이지 않는다)
python rotation_check_app.py real
```

브라우저에서 http://127.0.0.1:8765/angle.html 을 열고 원하는 각도를 넣는다. **실제 로봇이 움직이므로 비상정지 버튼 옆에 사람이 있어야 한다.** 결과는 `main/angle_log.csv`에 쌓인다.

`real` 없이 켜면 연습 모드다. 각도 확인은 쓸 수 없고, 안전 높이가 우리 로봇 기준이라 촬영·검출·좌표 변환까지만 된다.

## 현재 상태

- 합격 기준은 각도 오차 10° 이내, 위치 차이 40 mm 이내다.
- 잡을 때 지우개가 돌아가는 것을 줄이려고 잡는 중심을 11 mm 옮겼다(`pick_engine.py`의 `GRIP_SHIFT_BY_CLASS`). 이 변경은 계산으로만 확인했고 **실제 로봇에서는 아직 시험하지 않았다.**
- 긴 변으로 각도를 재므로 둥근 물체는 잴 수 없고, 180° 뒤집힌 것은 구분하지 못한다.

## 출처

[vision-ai-robot-lab](https://github.com/nickjeong-michelo/vision-ai-robot-lab) 실습 코드를 바탕으로 수정했다. 로봇 모델과 three.js의 라이선스는 각 폴더에 있다.
