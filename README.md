# part_alignment
정렬공정을 위한 시스템

## 실행

저장소를 받은 뒤 이 폴더에서 한 줄만 친다. Python 3.11, Windows에서 확인했다.

```
python start.py
```

브라우저에 시작 화면이 열리고, 거기서 프로그램을 고른다. 없는 패키지(OpenCV, NumPy, Pillow)는 처음 한 번 스스로 설치한다.

| 고르는 것 | 하는 일 | 더 필요한 것 |
|---|---|---|
| 정렬 앱 (`rotation_check`) | 부품의 각도를 재고, 등록한 각도로 돌려 놓는다. 각도 비교 화면도 있다 | 실제 장비에서는 `pip install mecheyeapi==2.6.0` |
| 파지 화면 (`practice_code`) | 부품 모양에서 손가락이 닿을 자리를 찾아 집고 정렬한다 | 이 폴더와 나란히 수업 저장소 `team-robot-lab`. 연습에도 필요하다 |
| 시뮬레이션 (`simulation`) | 브라우저에서만 돈다. 캠, 개스킷, 플랜지, 키홈 임펠러의 각도 재기 등 | 없음 |

카메라와 로봇은 한 번에 한 프로그램만 쓴다. 하나를 끄고 다른 것을 열며, 일하는 중인 프로그램은 꺼지지 않는다. 끝낼 때는 명령을 친 창에서 Ctrl+C를 누른다. 그 창을 그냥 닫으면 일하는 중이어도 꺼지므로 로봇이 멈춘 뒤에 닫는다.





기획안: https://docs.google.com/document/d/1Qf_nF5Lq67vAogAv7WCEWLnnOp7ceEC4yVqznXTCafQ/edit?usp=sharing
