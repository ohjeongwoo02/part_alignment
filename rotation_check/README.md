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

Python 3.11, Windows에서 확인했다. 검출 모델(`vision/model.pt`, 176 MB)은 Git LFS로 올렸으므로 [Git LFS](https://git-lfs.com)가 있어야 받아진다.

```
git lfs install
git clone https://github.com/ohjeongwoo02/part_alignment.git
cd part_alignment/rotation_check
pip install -r requirements.txt
```

`vision/model.pt`가 1 KB 정도로 작으면 모델이 아니라 주소만 받아진 것이다. 저장소 폴더에서 `git lfs pull`을 실행한다.

## 설정 파일

모두 저장소에 들어 있다. **우리 로봇과 카메라에서 잰 값이므로 다른 장비에 그대로 쓰면 안 된다.** 로봇, 카메라, 그리퍼, 작업대 위치가 바뀌면 아래 방법으로 다시 만든다.

| 파일 | 내용 | 다시 만드는 방법 |
|---|---|---|
| `vision/model.pt` | 물체 검출 모델 (cup, doll, eraser) | 다시 학습한다 (학습 코드는 이 저장소에 없다) |
| `robot/robot.json` | 로봇 IP, 작업 범위, 속도, 촬영 자세, 그리퍼 길이 | IP와 그리퍼 길이는 직접 고치고, 나머지는 `robot`에서 `python 1_save_home.py real` |
| `robot/intrinsics.json` | 카메라 내부값 | `robot`에서 `python 1_save_intrinsics.py` |
| `robot/eye_in_hand.json` | 손목 카메라가 달린 위치 | `robot`에서 `python 0_handeye.py real` |
| `robot/T_base_cam.json` | 촬영 자세에서 카메라의 위치 | `robot`에서 `python 1_save_home.py real` |
| `robot/offset.json` | 위치 보정값 | 평균 위치 오차를 재서 직접 고친다 |
| `motion/place.json` | 물체별 놓을 자리 | `motion`에서 `python 1_save_place.py class` |
| `main/pick_settings.json` | 집는 깊이, 손목 회전 범위 | 직접 고친다 |
| `main/calib_board.json` | 카메라 보정판 크기 | 직접 고친다 |

`1_save_home.py real`을 실행하면 `offset.json`이 지워지므로, 실행한 뒤 보정값을 다시 재야 한다.

### 처음 한 번 직접 찍어야 하는 사진

빈 작업대 사진(`vision/captures/floor_depth.tiff`)은 저장소에 없다. 로봇을 촬영 자세에 두고 작업대를 비운 뒤 찍는다. 이 사진이 없으면 각도 확인을 시작하지 않는다.

```
cd vision
python 1_capture_scene.py new
```

## 실행

```
cd main
python readiness.py real              # 파일과 설정값 점검 (로봇은 움직이지 않는다)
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
