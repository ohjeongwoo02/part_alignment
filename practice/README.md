# 부품 방향 정렬 (연습)

집기 → 돌려서 놓기 → 다시 찍어 확인 → 틀어지면 다시 맞추기(최대 2번) → 그래도 안 되면 통에 빼기.
`code/` 폴더의 로봇·그리퍼·카메라 파일을 고치지 않고 불러 쓴다. **학습한 모델은 쓰지 않는다.**

## 지금 쓰는 것: `pick_align.py` (기획안대로 부품 하나)

찍기 → 각도 재기 → 틀어지지 않는 각도로 집기 → 옮기면서 돌리기 → 벨트에 놓기. 놓은 뒤 확인과 기록은 아직 없다.

```bash
python pick_align.py hub          # 연습. hub 대신 motor, stator, eraser
python pick_align.py hub real     # 실제 로봇
python pick_align.py hub real check   # 놓은 뒤 다시 찍어 오차를 captures/angle_log.csv에 기록
```

- 바꾸는 값은 파일 위쪽 「바꿔 쓰는 값」에 있다: 놓는 방향 `TARGET_DEG`, 놓는 자리 `PLACE_XY`, 파지 번호 `GRIP_PRESET`, 속도
- 각도 재는 부분은 `part_angle.py`, 연습용 가짜 작업대는 `sim.py`
- `python pick_align.py auto real check`는 부품 이름을 적지 않아도 된다. `refs/`에 있는 부품의 높이 지도와 겹쳐 보아 이름과 각도를 알고, 잡을 각도도 모양에서 정한다(`anypart.py`). 새 부품은 `python new_part.py 이름 파지번호`로 사진 한 장 찍어 등록한다
- 명령 끝에 `twice`를 붙이면 제자리에서 한 번 물었다 놓고 다시 찍은 뒤 집는다. 물면서 밀린 거리와 돈 각도를 `captures/squeeze_log.csv`에 적는다. 손끝 높이는 여러 개를 견줘 점수(닿는 거리 차이 + 손목 회전 × 0.02 + 평소 깊이에서 벗어난 mm × 0.1)가 낮은 것을 쓴다
- `grip_fix.json`은 사진 좌표와 로봇 좌표의 어긋남이다(12/29 지우개로 두 자리에서 구함). `real`에서 자동으로 쓴다. 카메라를 건드리거나 홈 자세를 바꾸면 다시 구한다
- 플랜지~손가락 끝 길이는 `pick_align.py`의 `FINGER_MM`(296)이다. `robot.json`의 `tool_offset_mm`은 쓰지 않는다. 펜던트 TCP 길이는 코드가 알아내서 뺀다
- `real` 전에 할 일: 그리퍼 길이 재기, 로봇을 촬영 자세로, **벨트를 놓은 채 부품만 치우고** `code/D5`에서 `python 1_capture_scene.py new`
- 첫 부품은 위에서 한 번 멈춘다. 높이와 턱 방향을 확인하고 `y`를 눌러야 내려간다

아래는 전에 만든 것이다.

## `line_up.py`: 여러 개를 한 줄로 (놓은 뒤 확인 없음)

처음에 한 번 찍기 → 하나씩 집기 → 옮기면서 돌리기 → 벨트 위에 같은 방향, 75 mm 간격으로 한 줄 놓기.

```bash
python line_up.py             # 연습
python line_up.py real air    # 실제 로봇, 빈손으로 100 mm 띄워서
python line_up.py real        # 실제로 집기. 부품마다 Enter
python line_up.py real auto   # 실제로 집기. 처음 한 번만 Enter
```

- 놓는 자리는 `settings.json`의 `belt`: 첫 칸 `first_xy_mm`, 간격 `step_mm`, 칸 수 `count`, 작업대에서 벨트 윗면까지 높이 `height_mm`
- `part=eraser`: 칠판지우개 같은 네모난 물건. 크기는 미리 적지 않고 사진에서 잰다. 폭 약 25~67 mm, 높이 13 mm 이상이고 길이가 폭의 1.5배쯤 넘어야 한다. 목표 0°는 짧은 면이 베이스 +X를 보는 방향이다. 놓는 자리는 2칸(가운데 X 205, 350, Y 0)이고 X 140~415, Y -50~50은 비운다. 물건은 Y -170보다 아래에 둔다. 파지 번호 3, 깊이 16 mm는 `code/D8/gripper_io.py`의 지우개 값이다
- 못 집거나 떨어뜨려도 모르고 다음 부품으로 간다. 사람이 보고 있어야 한다
- 결과는 `align.db`의 `line_result` 표. 놓은 뒤 실제 각도(`final_deg`)는 비어 있다. 나중에 재서 `align_db.set_final(line_id, 각도)`로 넣으면 `align_db.line_accuracy()`가 부품별 정확도를 계산한다

실제로 돌리기 전에는 아래 「실제 로봇」 1~6번을 `align.py` 대신 `line_up.py`로 한다. 5번에서 비울 자리는 X 170~395, Y 10 한 줄이다.

아래는 놓을 때마다 찍어서 확인하는 `align.py` 설명이다(나중에 쓴다).

## 연습 (로봇·카메라 없이)

```bash
cd project/practice
python align.py                    # 고정자
python align.py part=oldham_disc   # 올덤 디스크
python align.py seed=3             # 부품 각도를 다르게
```

`captures/photos/`에 집기 전, 놓은 뒤 사진이 남는다. 빨간 선이 실제 방향, 흰 선이 목표 방향이다.

## 실제 로봇

한 사람은 비상정지 버튼 옆에 있는다. 이동 중에는 이 프로그램으로 멈출 수 없다.

1. 플랜지에서 다 닫은 손가락 끝까지 자로 잰다. `code/D6/robot.json`의 `tool_offset_mm`와 같은지 본다(지금 127, 강사 실측은 177).
2. 트레이와 받침이 있으면 두께를 `settings.json`의 `tray_thick_mm`, `pad_thick_mm`에 넣는다.
3. JRT GUI에서 약 70 mm만 벌어지는 자리를 **대기 위치 2번**에 저장한다(`wait_preset` 2). 1번은 다 벌리는 자리로 두고 지우개가 쓴다. 지우개만 할 때는 이 단계를 건너뛴다. 잰 지름을 `open_diameter_mm`에 넣는다. 그다음 `checked`의 `open_diameter`를 `true`로 바꾼다.
4. 작업대를 비우고 `code/D5`에서 `python 1_capture_scene.py new`로 빈 작업대를 찍는다.
5. 고정자 1개만 트레이에 놓고, 놓는 자리(X 282.5, Y 10)는 비운다.
6. `python align.py real air`로 100 mm 띄워 한 번 움직인다. 화면에 나온 높이와 자로 잰 높이가 같으면 `gripper_length`, `air_run`을 `true`로 바꾼다. **다르면 집지 않는다.**
7. `python align.py real`로 1개를 해 본다. 잘되면 개수를 늘린다.

## 파일

| 파일 | 하는 일 |
|---|---|
| `line_up.py` | 확인 없이 벨트에 한 줄로 놓기 |
| `align.py` | 순서, 경로 검사, 로봇 이동, 재시도 |
| `vision.py` | 깊이 사진에서 부품을 찾고 방향(0~360°)을 잰다 |
| `sim.py` | 연습용 가짜 작업대 |
| `align_db.py` | 결과 저장(SQLite) |
| `settings.json` | 부품 치수, 목표 각도, 허용 오차, 재시도 횟수, 자리 |

## 아직 확인하지 않은 것

- 실제 카메라로 찍은 고정자·디스크 사진
- 실제 로봇 동작과 걸리는 시간
- 손목을 돌렸을 때 부품 가운데가 어긋나는 정도(`offset.json`은 손목을 돌리지 않고 잰 값이다)
