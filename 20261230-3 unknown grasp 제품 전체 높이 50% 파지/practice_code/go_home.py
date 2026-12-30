"""로봇을 촬영 자세(홈)로 보낸다. 먼저 곧게 위로 올린 뒤 홈으로 간다. 카메라와 그리퍼는 건드리지 않는다.

실행: python go_home.py          연습. 아무것도 움직이지 않는다
      python go_home.py real     실제 로봇
이동 중에는 이 프로그램으로 멈출 수 없다. 펜던트 비상정지를 누른다.
"""

import sys

from pick_align import CODE, FINGER_MM, Stop, match_tcp, robot_io


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    real, robot = "real" in sys.argv[1:], None
    base = robot_io.load_limits(CODE / "D6" / "robot.json")
    try:
        robot = robot_io.connect(real, base)
        if robot_io.at_home(robot, base):
            print("이미 홈 자세입니다.")
            return
        limits, _ = match_tcp(robot, base, FINGER_MM)  # 펜던트 TCP와 상관없이 손가락 끝 높이를 맞게 안다
        tip = robot_io.to_tip(limits, robot.tool_pose())
        up = max(0.0, limits.workspace_mm[2][1] - tip.z_mm)
        far = max(abs(a - b) for a, b in zip(robot.joints_deg(), base.home_joints_deg))
        print(f"지금 손가락 끝: X {tip.x_mm:.0f} Y {tip.y_mm:.0f} Z {tip.z_mm:.0f} mm. 위로 {up:.0f} mm 올린 뒤 홈으로 갑니다. 가장 많이 도는 관절 {far:.0f}°")
        if real and input("비상정지 옆에 사람이 있고, 로봇 둘레에 손이 없으면 Enter (그만두려면 q) > ").strip().lower() == "q":
            return
        robot_io.move_home(robot, limits)
        print("홈 자세에 왔습니다.")
    except (Stop, robot_io.SafetyError, KeyboardInterrupt) as e:
        print(f"\n멈춤: {e or '사용자가 그만뒀습니다.'}")
        raise SystemExit(1) from None
    finally:
        if robot is not None:
            robot.close()


if __name__ == "__main__":
    main()
