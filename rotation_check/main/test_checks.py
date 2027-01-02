"""로봇 없이 하는 점검: python test_checks.py. 연습 모드만 쓰고, 임시 폴더에 복사해 돌려서 저장소의 기록은 건드리지 않는다."""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np


def stopped(work) -> SystemExit | None:
    try:
        work()
    except SystemExit as e:
        return e
    return None


def ready(app_module, root: Path):
    """가상 스텝모터를 찍고 경로까지 만든 화면."""
    import shape_fit

    tray = app_module.App(root, False).tray
    tray.clear_slots({})
    tray.rng = np.random.default_rng(0)
    tray.shoot({"fake": "스텝모터"})
    tray.reg, tray.name = shape_fit.ready()["스텝모터"] | {"photo": "x"}, "스텝모터"
    tray._measure_all()
    return tray, {"clear_ok": True, "token": tray.plan({})["token"]}


def check_run_options(_app, _root):
    from tray_run import REDO_MAX, SPEED_MIN, run_options

    assert run_options({}, 200.0) == (1, 60.0) and run_options({}, 40.0) == (1, 40.0)
    assert run_options({"redo": 0, "speed": SPEED_MIN}, 200.0) == (0, SPEED_MIN)
    assert run_options({"redo": REDO_MAX, "speed": 200}, 200.0) == (REDO_MAX, 200)
    for bad in ({"redo": -1}, {"redo": REDO_MAX + 1}, {"redo": True}, {"redo": 1.5}, {"redo": None}, {"speed": SPEED_MIN - 1}, {"speed": 201}, {"speed": True}, {"speed": "60"}, {"speed": float("nan")}):
        assert stopped(lambda: run_options(bad, 200.0)), bad


def check_no_part(app_module, root):
    """부품이 없을 때만 「트레이가 비었다」로 본다. 안내 문장이 달라도, 다른 오류여도 헷갈리지 않는다."""
    import tray_angle

    tray, _ = ready(app_module, root)
    w, there = tray._ready(), tray.poses
    tray.poses = []
    assert isinstance(stopped(tray._look_tray), tray_angle.NoPart)  # 사진 어디에도 없다
    assert tray._next_round(w) is False
    tray.poses = [(300.0, -20.0, 0.0)]  # 놓을 칸에만 있다
    assert isinstance(stopped(tray._look_tray), tray_angle.NoPart)
    tray.poses = there

    def broken():
        raise SystemExit("부품을 찾지 못했습니다라는 말이 든 다른 오류")

    tray._look_tray = broken
    assert stopped(lambda: tray._next_round(w)), "다른 오류를 빈 트레이로 봤다"


def check_missed(app_module, root):
    """집지 못해 처음 자리에 남은 것만 missed다."""
    tray, body = ready(app_module, root)
    out = tray.run(body)
    assert out["ok"] and not out["results"][0]["check"].get("missed"), out["reason"]
    tray, body = ready(app_module, root)
    tray._fake_move = lambda *_args: None  # 로봇은 움직였지만 부품은 그대로 있다
    out = tray.run(body)
    c = out["results"][0]["check"]
    assert c["missed"] is True and c["why"].startswith("집지 못했습니다"), c


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    here, failed = Path(__file__).resolve().parent.parent, []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "rotation_check"
        shutil.copytree(here, root, ignore=shutil.ignore_patterns("__pycache__", "captures", "*.csv"))
        sys.path.insert(0, str(root / "main"))
        import rotation_check_app

        for check in (check_run_options, check_no_part, check_missed):
            try:
                check(rotation_check_app, root)
                print("통과:", check.__name__)
            except (Exception, SystemExit) as e:  # noqa: BLE001 하나가 깨져도 나머지를 본다
                failed.append(check.__name__)
                print("실패:", check.__name__, type(e).__name__, e)
    if failed:
        raise SystemExit(f"{len(failed)}개 실패")


if __name__ == "__main__":
    main()
