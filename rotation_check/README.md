# 부품 방향 정렬

제각각인 각도로 놓인 부품을 깊이 사진으로 재고, 등록할 때의 각도로 돌려 놓은 뒤 다시 찍어 확인한다.

장비: HCR-3A, JRT JEGK-4276P 그리퍼, Mech-Eye NANO-GL(손목 장착)

## 파일

| 파일 | 하는 일 |
|---|---|
| `main/rotation_check_app.py` | **실행 파일.** 화면을 열고 요청을 받는다 |
| `main/tray_angle.py` | 깊이 점에서 기준면을 찾고, 특이점을 등록하고, 부품마다 회전각을 구한다 |
| `main/tray_run.py` | 집어서 돌려 놓는 경로, 로봇 이동, 놓은 뒤 확인 |
| `main/app/tray.html`, `tray.js` | 화면 |
| `main/compare_angle.py` | 높이 지도 계산, 회전각 알고리즘 7가지 비교 |
| `main/pick_engine.py`, `angle_check.py`, `look_shot.py` | 로봇 연결과 도달 검사, 카메라 자세 계산, 촬영 |
| `main/paper_live.py` | 각도기 용지 맞춤 |
| `robot/` | 로봇 통신과 안전 검사, 카메라 보정 |
| `gripper/`, `motion/`, `common/`, `vision/` | 그리퍼, 이동 경로, 로봇 모델, 카메라 촬영 |
| `positions.md` | 집는 위치와 놓는 위치 좌표 |

코드가 폴더 이름으로 서로를 찾으므로, 이름을 바꾸려면 코드 속 경로도 함께 고쳐야 한다.

## 설치

Python 3.11, Windows에서 확인했다.

```
git clone https://github.com/ohjeongwoo02/part_alignment.git
cd part_alignment/rotation_check
pip install -r requirements.txt
```

## 설정 파일

**우리 로봇과 카메라에서 잰 값이므로 다른 장비에 그대로 쓰면 안 된다.** 로봇, 카메라, 그리퍼, 작업대 위치가 바뀌면 다시 만든다.

| 파일 | 내용 | 다시 만드는 방법 |
|---|---|---|
| `robot/robot.json` | 로봇 IP, 작업 범위, 속도, 촬영 자세, 그리퍼 길이 | IP와 그리퍼 길이는 직접 고치고, 나머지는 `robot`에서 `python 1_save_home.py real` |
| `robot/intrinsics.json` | 카메라 내부값 | `robot`에서 `python 1_save_intrinsics.py` |
| `robot/eye_in_hand.json` | 손목 카메라가 달린 위치 | `robot`에서 `python 0_handeye.py real` |
| `robot/T_base_cam.json` | 촬영 자세에서 카메라의 위치 | `robot`에서 `python 1_save_home.py real` |
| `robot/grip_fix.json` | 위치 보정값 | `code/pick_align.py stator real center`로 다시 잰 뒤 복사한다 |
| `robot/offset.json` | `grip_fix.json`이 없을 때만 쓰는 위치 보정값 | 평균 위치 오차를 재서 직접 고친다 |
| `main/pick_settings.json` | 집는 깊이, 손목 회전 범위 | 직접 고친다 |

## 사용법

특이점(단자대, 홈, 커넥터)이 있는 같은 부품 여러 개를 사진 한 장으로 재고, 정한 각도로 돌려 놓는다. 12/29에 실제 로봇으로 디스크 하나를 옮긴 기록이 한 번 있다. 놓은 뒤 자동 확인은 가상 사진과 대역 로봇으로만 시험했다.

```
cd main
python rotation_check_app.py          # 연습: 가상 부품, 로봇과 카메라 없음
python rotation_check_app.py real     # 실제 장비
python tray_angle.py                  # 각도 계산 자체 점검
```

실행하면 브라우저에 http://127.0.0.1:8765/tray.html 만 열린다. 창을 열지 않으려면 뒤에 `--no-browser`를 붙인다.

1. **기준 정하기**: 부품을 놓고 싶은 방향으로 두고 「한 장 찍고 재기」를 누른다. 사진이나 3D 점에서 특이점이 있는 면을 누른다. **그때 특이점이 향한 각도가 놓을 각도가 된다.** 이름을 붙여 저장하면 다음부터 불러 쓴다.
2. **다시 찍기**: 부품을 아무 각도로 돌려 놓고 「한 장 찍고 재기」를 누른다. 면은 다시 누르지 않는다.
3. **놓는 위치**: 사진을 위에서 본 모양으로 편 그림에서 누르거나 X, Y를 넣고 「설정 저장」을 누른다. 흰 점선 안에만 놓을 수 있다(깊이가 찍히는 범위에서 35 mm 안쪽). 펜던트로 손끝을 놓을 자리 위에 옮긴 뒤 「지금 로봇 자리를 1번 칸으로」를 눌러도 된다.
4. **정렬 시작**: 확인란 두 개를 체크하고 누른다. **확인 창에서 승낙하면 로봇이 움직인다.**
5. **확인**: 다 옮기면 촬영 대기 자세로 돌아와 자동으로 다시 찍고, 놓을 각도와의 차이와 위치 차이를 표에 보여 준다. 단계마다 걸린 시간도 나온다.

또 시험하려면 부품을 치우고 「칸을 비웠음」을 누른다. 못 잰 부품은 잰 부품을 옮긴 뒤 수직 위에서 다시 찍고, 재어지면 옮긴다.

부품을 놓을 때 지킬 것:

- 부품 중심 사이를 100 mm 넘게 띄운다. 벌린 그리퍼 안지름이 120 mm다.
- 로봇 좌표로 대략 X 215~390, Y -300~70 안에 둔다. 그 밖은 깊이가 찍히지 않는다.
- 특이점을 등록할 때는 그 면이 카메라에 잘 보이게 둔다.
- 한 사진에는 같은 부품만 둔다. 종류는 구분하지 못한다.
- 부품을 바꾸면 「턱 각도」도 확인한다. 특이점에서 첫 턱까지의 각도이고 기본값은 60°다. 연습에서 디스크는 90°로 맞춰 시험했다.

놓는 위치의 기본값은 X 300, Y -20이다. 부품과 놓을 자리는 100 mm 넘게 떨어져야 한다. 여섯 칸은 사진 안에 부품 여섯 개와 함께 들어가지 않으므로, 지금은 「한 개만」으로 쓴다.

집는 깊이와 JRT 파지 번호는 화면의 「집는 설정」에서 정하고 `main/tray_place.json`에 저장된다. 기본값은 올덤용인 파지 6번, 몸통 윗면에서 6 mm다(고정자 5번, 스텝모터 7번). 손끝은 작업대 위 10 mm보다 내려가지 않는다.

이 화면은 실제 장비에서 `robot/grip_fix.json`으로 위치를 보정한다. 사진 좌표와 로봇 좌표가 약 7° 돌아가 있고 그리퍼 가운데가 손목 축에서 약 4 mm 치우쳐 있어, 자리마다 다른 양을 더한다. 화면의 좌표와 각도는 모두 사진 기준이다. **각도는 붙여 둔 각도기 용지처럼 사진 오른쪽이 0°다**(로봇 X+는 90°). 용지를 다르게 붙이면 `tray_angle.py`의 `SHOW_DEG`를 바꾼다. 카메라나 홈 자세가 바뀌면 `code/pick_align.py stator real center`로 다시 재서 이 파일을 바꾼다.

결과와 중간에 멈춘 이유는 `main/tray_angles.csv`, 단계별 시간은 `main/tray_times.csv`에 쌓인다. 등록한 특이점은 `main/parts/`, 놓는 위치는 `main/tray_place.json`에 저장된다.

## 각도기 용지 붙이기

`../protractor/protractor_A4.pdf`를 100%로 인쇄해 집는 자리와 놓는 자리에 붙일 때 쓴다. 카메라 화면을 보면서 어느 쪽으로 몇 mm 옮기고 몇 도 돌릴지 알려 준다. **로봇은 움직이지 않는다.** 촬영 대기 자세가 아니면 안내하지 않는다.

```
cd main
python paper_live.py          # http://127.0.0.1:8770
python paper_live.py test     # 카메라 없이 자체 점검
```

놓는 자리는 「여러 부품 정렬」에 저장한 1번 칸이고, 집는 자리는 `paper_live.py`의 `PICK`이다. 2 mm, 1° 안이면 맞은 것으로 본다. 켜져 있는 동안 다른 앱은 카메라를 쓸 수 없으므로, 다 붙이면 화면의 「끝내기」를 누른다.

## 알고리즘 비교

둥근 부품과 네모난 부품 모두 같은 명령으로 비교한다. 점군 맞추기(ICP)까지 보려면 `pip install open3d`가 필요하고, 없으면 그것만 빠진다.

```
cd main
python compare_angle.py                          # 가상 부품 5종, 카메라 없이 (약 2분)
python compare_angle.py demo 고정자 스텝모터     # 고른 가상 부품만
python compare_angle.py shoot                    # 실제 카메라. 로봇에는 접속하지 않는다
python compare_angle.py files 기준.tiff 새.tiff --true 40   # 찍어 둔 깊이 사진
```

기준 사진을 찍으면 높이 지도 창이 열린다. 특이점(단자대, 홈, 커넥터)을 마우스로 끌어 고르고 Enter를 누른다. 쓸 수 없는 자리면 이유를 알려 주고 다시 고르게 한다. `c`를 누르면 드래그 방식만 빼고 비교한다.

| 방식 | 읽을 원과 자를 높이 |
|---|---|
| 원둘레 높이 비교 | 부품 모양에서 자동으로 정한다 |
| 드래그 특이점 | 고른 네모에서 정한다. 바닥 쪽 특이점도 쓸 수 있다 |

그다음 각도 계산은 둘이 같다. `main/captures/compare/last.png`에서 노란 화살표가 새 사진에서도 고른 특이점을 가리키면 제대로 잰 것이다.

`shoot`은 부품 하나를 0° 방향으로 놓고 한 장, 돌려 놓고 한 장씩 찍는다. **찍는 동안 카메라(로봇)를 움직이면 안 된다.** 부품은 사진 가운데에 하나만 두고, 각도는 위에서 볼 때 반시계 방향이 +다. 결과는 `results/angle_compare.csv`에 쌓인다.

## 출처

[vision-ai-robot-lab](https://github.com/nickjeong-michelo/vision-ai-robot-lab) 실습 코드를 바탕으로 수정했다. 로봇 모델과 three.js의 라이선스는 각 폴더에 있다.
