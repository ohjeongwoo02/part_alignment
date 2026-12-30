"""방향 정렬 셀 DB (SQLite). 다른 코드는 이 파일의 함수만 불러 쓴다.

실행: python align_db.py          align.db를 만들고 표와 부품 3종을 넣는다 (여러 번 실행해도 된다)
연습: python align_db.py sample   로봇 없이 가짜 결과를 align_sample.db에 넣고 관리 화면용 숫자를 출력한다
"""

import random
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRACTICE = __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "sample"
DB_PATH = HERE / ("align_sample.db" if PRACTICE else "align.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS part (              -- 부품 기준 (설정 화면)
    part_id       INTEGER PRIMARY KEY,
    name          TEXT NOT NULL UNIQUE,        -- 모델 클래스 이름과 똑같이 쓴다 (target.json의 name)
    name_ko       TEXT NOT NULL,               -- 화면에 보일 이름
    ref_feature   TEXT NOT NULL,               -- 방향 기준
    target_deg    REAL NOT NULL DEFAULT 0,     -- 목표 각도
    tolerance_deg REAL NOT NULL DEFAULT 2 CHECK (tolerance_deg > 0),
    symmetry_deg  REAL NOT NULL DEFAULT 360 CHECK (symmetry_deg > 0),  -- 이만큼 돌리면 똑같아 보인다
    tray_slot     INTEGER UNIQUE               -- 트레이 자리 번호
);
CREATE TABLE IF NOT EXISTS model (             -- 학습한 모델
    model_id      INTEGER PRIMARY KEY,
    version       TEXT NOT NULL UNIQUE,
    trained_at    TEXT NOT NULL,
    photo_count   INTEGER,
    is_active     INTEGER NOT NULL DEFAULT 0 CHECK (is_active IN (0, 1))
);
CREATE TABLE IF NOT EXISTS job (               -- 「정렬 시작」 한 번
    job_id        INTEGER PRIMARY KEY,
    model_id      INTEGER REFERENCES model(model_id),
    started_at    TEXT NOT NULL,
    ended_at      TEXT,
    practice      INTEGER NOT NULL CHECK (practice IN (0, 1))  -- 1 연습, 0 실제 장비
);
CREATE TABLE IF NOT EXISTS align_result (      -- 부품 하나를 정렬한 결과
    result_id     INTEGER PRIMARY KEY,
    job_id        INTEGER NOT NULL REFERENCES job(job_id),
    part_id       INTEGER NOT NULL REFERENCES part(part_id),
    created_at    TEXT NOT NULL,
    score         REAL,                        -- 검출 점수 0~1
    detected_deg  REAL,                        -- 집기 전 각도
    final_deg     REAL,                        -- 놓은 뒤 다시 찍어 잰 각도. 실패하면 NULL
    error_deg     REAL,                        -- 목표와의 차이. add_result가 계산한다
    cycle_s       REAL,                        -- 걸린 시간
    is_ok         INTEGER NOT NULL CHECK (is_ok IN (0, 1)),
    reason        TEXT,                        -- 실패한 이유
    photo_path    TEXT,                        -- 놓은 뒤 사진
    before_path   TEXT,                        -- 집기 전 사진
    turn_deg      REAL,                        -- 돌린 각도. +는 반시계, -는 시계
    tries         INTEGER NOT NULL DEFAULT 0,  -- 다시 맞춘 횟수
    error_log     TEXT                         -- 놓을 때마다 잰 오차. 예: 8.0,5.1,6.2
);
CREATE TABLE IF NOT EXISTS line_result (       -- line_up.py가 벨트에 놓은 부품 하나
    line_id       INTEGER PRIMARY KEY,
    job_id        INTEGER NOT NULL REFERENCES job(job_id),
    part_id       INTEGER NOT NULL REFERENCES part(part_id),
    created_at    TEXT NOT NULL,
    slot          INTEGER NOT NULL,            -- 벨트 칸 번호
    target_deg    REAL NOT NULL,               -- 그때의 목표 각도
    detected_deg  REAL NOT NULL,               -- 집기 전 각도
    turn_deg      REAL NOT NULL,               -- 돌린 각도. +는 반시계, -는 시계
    pick_x REAL, pick_y REAL,                  -- 집기 전 사진에서 잰 자리(mm)
    place_x REAL, place_y REAL,                -- 놓으라고 보낸 로봇 좌표(mm)
    cycle_s       REAL,
    before_path   TEXT,
    final_deg     REAL,                        -- 놓은 뒤 실제 각도. 재기 전에는 NULL
    error_deg     REAL                         -- 목표와의 차이. set_final이 계산한다
);
CREATE TABLE IF NOT EXISTS unknown_item (      -- 모르는 물체
    unknown_id    INTEGER PRIMARY KEY,
    job_id        INTEGER NOT NULL REFERENCES job(job_id),
    created_at    TEXT NOT NULL,
    color_path    TEXT NOT NULL,               -- 컬러 사진
    depth_path    TEXT,                        -- 깊이 사진
    height_mm     REAL,
    reason        TEXT,                        -- 왜 모른다고 봤나
    label_part_id INTEGER REFERENCES part(part_id),    -- 사람이 붙인 이름
    labeled_at    TEXT,
    used_model_id INTEGER REFERENCES model(model_id)   -- 이 사진으로 학습한 모델
);
"""

# name, name_ko, ref_feature, target_deg, tolerance_deg, symmetry_deg, tray_slot
PARTS = [
    ("tmed_stator", "고정자", "단자대", 0, 2, 360, 1),
    ("oldham_disc", "올덤 디스크", "가로지르는 홈", 0, 2, 180, 2),
    ("eraser", "칠판지우개", "긴 변", 0, 3, 180, 3),
]


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def connect():
    """부를 때마다 새로 연결하고, 끝나면 저장하고 닫는다. 중간에 오류가 나면 저장하지 않는다."""
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        with con:
            yield con
    finally:
        con.close()


def init_db() -> None:
    with connect() as con:
        con.executescript(SCHEMA)
        con.executemany(
            "INSERT OR IGNORE INTO part (name, name_ko, ref_feature, target_deg, tolerance_deg, symmetry_deg, tray_slot)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)", PARTS)


def angle_error(final_deg: float, target_deg: float, symmetry_deg: float) -> float:
    """목표와의 차이. 디스크(180)는 179도와 0도의 차이가 -1도다."""
    half = symmetry_deg / 2
    return round((final_deg - target_deg + half) % symmetry_deg - half, 2)


def get_part(name: str) -> dict:
    with connect() as con:
        row = con.execute("SELECT * FROM part WHERE name = ?", (name,)).fetchone()
    if row is None:
        raise ValueError(f"part 표에 '{name}'이 없습니다. 모델 클래스 이름과 part.name을 맞추세요.")
    return dict(row)


def set_part(name: str, target_deg: float, tolerance_deg: float) -> None:
    """설정 화면이나 설정 파일의 목표 각도와 허용 오차를 부품 표에 넣는다."""
    get_part(name)
    with connect() as con:
        con.execute("UPDATE part SET target_deg = ?, tolerance_deg = ? WHERE name = ?", (target_deg, tolerance_deg, name))


def add_model(version: str, photo_count: int | None = None) -> int:
    """새 모델을 등록한다. 검증이 끝나면 use_model로 바꿔야 쓰인다."""
    with connect() as con:
        return con.execute("INSERT INTO model (version, trained_at, photo_count) VALUES (?, ?, ?)",
                           (version, now(), photo_count)).lastrowid


def use_model(model_id: int) -> None:
    with connect() as con:
        if con.execute("SELECT 1 FROM model WHERE model_id = ?", (model_id,)).fetchone() is None:
            raise ValueError(f"모델 {model_id}번이 없습니다.")
        con.execute("UPDATE model SET is_active = (model_id = ?)", (model_id,))


def start_job(practice: bool) -> int:
    with connect() as con:
        row = con.execute("SELECT model_id FROM model WHERE is_active = 1").fetchone()
        return con.execute("INSERT INTO job (model_id, started_at, practice) VALUES (?, ?, ?)",
                           (row["model_id"] if row else None, now(), int(practice))).lastrowid


def end_job(job_id: int) -> None:
    with connect() as con:
        con.execute("UPDATE job SET ended_at = ? WHERE job_id = ?", (now(), job_id))


def add_result(job_id: int, name: str, detected_deg=None, final_deg=None, score=None,
               cycle_s=None, reason=None, photo_path=None, before_path=None, turn_deg=None, tries=0, error_log=None) -> dict:
    """정렬 결과를 저장한다. 오차와 합격은 여기서만 계산한다. final_deg가 없으면 실패다."""
    part = get_part(name)
    error = None if final_deg is None else angle_error(final_deg, part["target_deg"], part["symmetry_deg"])
    is_ok = error is not None and abs(error) <= part["tolerance_deg"]
    if not is_ok and reason is None:
        reason = "각도를 확인하지 못함" if error is None else "허용 오차를 넘음"
    with connect() as con:
        rid = con.execute(
            "INSERT INTO align_result (job_id, part_id, created_at, score, detected_deg, final_deg, error_deg,"
            " cycle_s, is_ok, reason, photo_path, before_path, turn_deg, tries, error_log) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (job_id, part["part_id"], now(), score, detected_deg, final_deg, error, cycle_s, int(is_ok), reason,
             None if photo_path is None else str(photo_path), None if before_path is None else str(before_path),
             turn_deg, tries, error_log)).lastrowid
    return {"result_id": rid, "error_deg": error, "is_ok": is_ok}


def add_line(job_id: int, name: str, **values) -> int:
    """벨트에 놓은 부품 하나를 저장한다. 실제 각도는 나중에 set_final로 넣는다."""
    part = get_part(name)
    row = {"job_id": job_id, "part_id": part["part_id"], "created_at": now(), "target_deg": part["target_deg"], **values}
    with connect() as con:
        return con.execute(f"INSERT INTO line_result ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", tuple(row.values())).lastrowid


def set_final(line_id: int, final_deg: float) -> float:
    """놓은 뒤 잰 실제 각도를 넣고 오차를 돌려준다."""
    with connect() as con:
        row = con.execute("SELECT r.target_deg, p.symmetry_deg FROM line_result r JOIN part p USING (part_id) WHERE line_id = ?", (line_id,)).fetchone()
        if row is None:
            raise ValueError(f"line_result에 {line_id}번이 없습니다.")
        error = angle_error(final_deg, row["target_deg"], row["symmetry_deg"])
        con.execute("UPDATE line_result SET final_deg = ?, error_deg = ? WHERE line_id = ?", (final_deg, error, line_id))
    return error


def line_accuracy(practice: bool = False) -> list[dict]:
    """부품별 놓은 개수, 각도를 잰 개수, 합격 수, 평균 오차(크기), 가장 큰 오차. 재지 않은 부품은 정확도에 넣지 않는다."""
    with connect() as con:
        rows = con.execute("""
            SELECT p.name_ko, COUNT(*) AS placed, COUNT(r.error_deg) AS measured,
                   SUM(ABS(r.error_deg) <= p.tolerance_deg) AS ok,
                   ROUND(AVG(ABS(r.error_deg)), 2) AS avg_error_deg, ROUND(MAX(ABS(r.error_deg)), 2) AS max_error_deg
            FROM line_result r JOIN part p USING (part_id) JOIN job j USING (job_id)
            WHERE j.practice = ? GROUP BY p.part_id ORDER BY p.part_id""", (int(practice),)).fetchall()
    return [dict(r) for r in rows]


def add_unknown(job_id: int, color_path, depth_path=None, height_mm=None, reason=None) -> int:
    with connect() as con:
        return con.execute(
            "INSERT INTO unknown_item (job_id, created_at, color_path, depth_path, height_mm, reason) VALUES (?, ?, ?, ?, ?, ?)",
            (job_id, now(), str(color_path), None if depth_path is None else str(depth_path), height_mm, reason)).lastrowid


def label_unknown(unknown_id: int, name: str) -> None:
    """관리 화면에서 사람이 이름을 붙인다."""
    part = get_part(name)
    with connect() as con:
        con.execute("UPDATE unknown_item SET label_part_id = ?, labeled_at = ? WHERE unknown_id = ?",
                    (part["part_id"], now(), unknown_id))


def summary(practice: bool = False) -> list[dict]:
    """부품별 개수, 합격 수, 평균 오차(크기), 평균 시간. 연습과 실제 장비는 섞지 않는다."""
    with connect() as con:
        rows = con.execute("""
            SELECT p.name_ko, COUNT(*) AS total, SUM(r.is_ok) AS ok,
                   ROUND(AVG(ABS(r.error_deg)), 2) AS avg_error_deg, ROUND(AVG(r.cycle_s), 1) AS avg_cycle_s
            FROM align_result r JOIN part p USING (part_id) JOIN job j USING (job_id)
            WHERE j.practice = ? GROUP BY p.part_id ORDER BY p.part_id""", (int(practice),)).fetchall()
    return [dict(r) for r in rows]


def make_sample() -> None:
    DB_PATH.unlink(missing_ok=True)
    init_db()
    use_model(add_model("v1", 80))
    job = start_job(practice=True)
    for i in range(30):
        name = PARTS[i % 2][0]
        add_result(job, name, detected_deg=random.uniform(-180, 180), final_deg=random.gauss(0, 1),
                   score=round(random.uniform(0.8, 1), 2), cycle_s=round(random.uniform(20, 25), 1))
    add_result(job, "oldham_disc", detected_deg=40, reason="집기 실패")
    label_unknown(add_unknown(job, "unknown/u001_color.png", "unknown/u001_depth.tiff", 31.5, "검출 결과 없음"), "tmed_stator")
    end_job(job)
    for row in summary(practice=True):
        print(row)


if __name__ == "__main__":
    if PRACTICE:
        make_sample()
    else:
        init_db()
    print("저장:", DB_PATH)
