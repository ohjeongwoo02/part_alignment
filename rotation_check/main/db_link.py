"""정렬 기록을 MariaDB에 넣는다. 기록의 원본은 언제나 CSV(tray_angles.csv, tray_times.csv)다.

작업이 끝날 때와 「관리」를 열 때, CSV에는 있고 DB에는 없는 작업을 찾아 넣는다. 그래서 DB가 꺼져 있던 동안의 기록도 다시 켜면 들어가고, 로봇은 DB를 기다리지 않는다.
접속 정보는 db.json이다. 비밀번호가 들어 있어 저장소에 올리지도, 남에게 보내지도 않는다. 없으면 python align_db.py setup으로 만든다.
"""

import threading
from datetime import datetime, timedelta
from pathlib import Path

import align_db
import history

HERE = Path(__file__).resolve().parent
PLACES = (HERE / "db.json", Path.home() / "part_alignment" / "practice_code" / "db.json")  # 이 폴더의 것이 먼저다. 다음은 practice_code에서 만든 것
CODE = {"고정자": "tmed_stator", "올덤": "oldham_disc", "스텝모터": "motor"}  # 등록 이름 → part.name
STEP_TABLE = """CREATE TABLE IF NOT EXISTS job_step (step_id INT AUTO_INCREMENT PRIMARY KEY, job_id INT NOT NULL REFERENCES job(job_id), seq INT NOT NULL, name VARCHAR(200) NOT NULL, seconds DOUBLE NOT NULL) DEFAULT CHARSET=utf8mb4"""
VIEWS = align_db.VIEWS | {"job_step": ("단계별 시간", "SELECT s.job_id AS 작업, j.ended_at AS 시각, s.seq AS 순서, s.name AS 단계, s.seconds AS 걸린_초 FROM job_step s JOIN job j USING (job_id) ORDER BY s.job_id DESC, s.seq")}


class Link:
    def __init__(self, real: bool) -> None:
        self.real, self.lock, self.ready = real, threading.Lock(), False

    def _open(self) -> None:
        """접속 정보를 고르고 표를 만든다. 안 되면 사람에게 보일 이유로 ValueError."""
        found = next((p for p in PLACES if p.exists()), None)
        if found is None:
            raise ValueError("DB 접속 정보(db.json)가 없습니다. main 폴더에서 python align_db.py setup을 한 번 실행하세요.")
        align_db.CONFIG = found
        if self.ready:
            return
        try:
            align_db.init_db()
            with align_db.connect() as con:
                con.execute(STEP_TABLE)
        except ImportError:
            raise ValueError("pymysql이 없습니다. python -m pip install pymysql을 실행하고 앱을 다시 켜세요.") from None
        self.ready = True

    def _part(self, con, name: str) -> int:
        code = CODE.get(name, name)
        con.execute("INSERT OR IGNORE INTO part (name, name_ko, ref_feature, target_deg, tolerance_deg, symmetry_deg) VALUES (?, ?, ?, ?, ?, ?)", (code, name, "등록한 방향", 0, 2, 360))
        return con.execute("SELECT part_id FROM part WHERE name = ?", (code,)).fetchone()["part_id"]

    def sync(self, main_dir: Path, tol: float) -> int:
        """DB에 없는 작업을 넣고 넣은 작업 수를 돌려준다. 작업 하나는 통째로 들어가거나 하나도 안 들어간다."""
        past, runs, new = history.read(main_dir, tol), {}, 0
        for r in past["rows"][::-1]:
            if r["result"] != "fail":  # 옮기지 않고 트레이에 남은 것은 결과가 아니다
                runs.setdefault(r["run"], []).append(r)
        with self.lock:
            self._open()
            for time, rows in runs.items():
                with align_db.connect() as con:
                    if con.execute("SELECT 1 FROM job WHERE ended_at = ? AND practice = 0", (time,)).fetchone():
                        continue
                    steps = past["steps"][time]
                    start = datetime.strptime(time, history.TIME) - timedelta(seconds=sum(s for _, s in steps))
                    job = con.execute("INSERT INTO job (part_id, started_at, ended_at, practice) VALUES (?, ?, ?, 0)", (self._part(con, rows[0]["name"]), start.strftime(history.TIME), time)).lastrowid
                    for r in rows:
                        photo = f"captures/work/{r['photo']}.jpg" if r["photo"] else ""
                        if r["result"] == "other":
                            con.execute("INSERT INTO unknown_item (job_id, created_at, color_path, reason) VALUES (?, ?, ?, ?)", (job, r["time"], photo, r["why"] or None))
                            continue
                        con.execute("INSERT INTO align_result (job_id, part_id, created_at, score, detected_deg, final_deg, error_deg, cycle_s, is_ok, reason, photo_path, turn_deg, tries, place_mm) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                    (job, self._part(con, r["name"]), r["time"], r["score"], r["first"], r["last"], r["off"], r["s"], int(r["result"] == "ok"),
                                     r["why"] or ("허용 오차를 넘음" if r["result"] == "bad" else None), photo or None, r["turn"], r["redo"], r["dist"]))
                    con.executemany("INSERT INTO job_step (job_id, seq, name, seconds) VALUES (?, ?, ?, ?)", [(job, n, name, s) for n, (name, s) in enumerate(steps, 1)])
                new += 1
        return new

    def later(self, main_dir: Path, tol: float) -> None:
        """로봇이 기다리지 않게 뒤에서 넣는다. 못 넣어도 CSV에 남아 있어 다음에 다시 넣는다."""
        def work() -> None:
            try:
                self.sync(main_dir, tol)
            except Exception as e:  # noqa: BLE001 DB 문제로 작업이 멈추면 안 된다
                print(f"DB에 넣지 못했습니다. 기록은 CSV에 있고 다음에 다시 넣습니다: {e}")
        if self.real:
            threading.Thread(target=work, daemon=True).start()

    def graph(self, main_dir: Path, tol: float) -> dict:
        """그래프에 쓸 실제 장비의 기록. 그래프는 app/graph.html이 그린다."""
        got = self.state(main_dir, tol)
        if not got["ok"]:
            return got
        with self.lock, align_db.connect() as con:
            rows = lambda sql: [dict(r) for r in con.execute(sql).fetchall()]
            return {
                "ok": True, "made": datetime.now().strftime(history.TIME),
                "results": rows("""SELECT r.created_at AS time, p.name_ko AS part, r.detected_deg AS first, r.final_deg AS last, r.error_deg AS off, r.is_ok AS ok, r.place_mm AS dist, r.tries AS redo, r.cycle_s AS s, r.reason AS why, p.tolerance_deg AS tol
                    FROM align_result r JOIN part p USING (part_id) JOIN job j USING (job_id) WHERE j.practice = 0 ORDER BY r.created_at, r.result_id"""),
                "others": rows("SELECT u.created_at AS time FROM unknown_item u JOIN job j USING (job_id) WHERE j.practice = 0 ORDER BY u.created_at"),
                "steps": rows("SELECT j.ended_at AS time, s.name, s.seconds AS s FROM job_step s JOIN job j USING (job_id) WHERE j.practice = 0"),
            }

    def state(self, main_dir: Path, tol: float, name: str = "") -> dict:
        """이어졌는지, 표마다 몇 줄인지. name이 있으면 그 표의 내용도 준다."""
        try:
            new = self.sync(main_dir, tol) if self.real else 0
            with self.lock:
                self._open()
                with align_db.connect() as con:
                    counts = {k: con.execute(f"SELECT COUNT(*) AS n FROM {k}").fetchone()["n"] for k in VIEWS}
                    out = {"ok": True, "address": align_db.address(), "new": new, "tables": [{"name": k, "title": VIEWS[k][0], "rows": n} for k, n in counts.items()]}
                    if name:
                        cur = con.execute(VIEWS[name][1] + " LIMIT 500")
                        out |= {"head": [c[0] for c in cur.description], "rows": [list(r) for r in cur.fetchall()]}
            return out
        except Exception as e:  # noqa: BLE001 이유를 화면에 보인다
            self.ready = False
            why = str(e) if isinstance(e, ValueError) else f"MariaDB에 연결하지 못했습니다. 윈도우 「서비스」에서 MariaDB가 실행 중인지 보세요. ({type(e).__name__}: {e})"
            return {"ok": False, "reason": why}
