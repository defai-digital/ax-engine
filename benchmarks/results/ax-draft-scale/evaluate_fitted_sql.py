"""Check generated SQLite answers against frozen, in-memory test cases."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from tokenizers import Tokenizer


def query_text(answer):
    text = answer.strip()
    fence = chr(96) * 3
    if text.startswith(fence) and text.endswith(fence):
        first, _, body = text.partition("\n")
        if first.lower() in (fence, fence + "sql", fence + "sqlite"):
            return body[:-3].strip()
    return text


def run_case(query, schema, case):
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(schema)
        table = db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchone()[0]
        if case["insert"]:
            placeholders = ", ".join("?" for _ in case["insert"][0])
            db.executemany(f'INSERT INTO "{table}" VALUES ({placeholders})', case["insert"])
        db.commit()
        db.execute("PRAGMA query_only=ON")
        # SQLite marks built-ins that have no side effects as SQLITE_INNOCUOUS.
        allowed_functions = {
            name.lower() for name, builtin, _, _, _, flags in db.execute("PRAGMA function_list")
            if builtin and flags & 0x200000
        }
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1024 * 1024)
        db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 32 * 1024)
        db.setlimit(sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH, 1024)
        ticks = 0

        def progress():
            nonlocal ticks
            ticks += 1
            return ticks > 500

        def authorize(action, first, second, _database, _source):
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ and first == table:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION and second.lower() in allowed_functions:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        db.set_authorizer(authorize)
        db.set_progress_handler(progress, 1000)
        expected = case["expected"]
        actual = db.execute(query).fetchmany(len(expected) + 1)
        return [list(row) for row in actual] == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("responses", type=Path)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    tasks = [json.loads(line) for line in args.fixtures.read_text().splitlines()]
    rows = [json.loads(line) for line in args.responses.read_text().splitlines()]
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(tasks) or set(by_id) != {t["id"] for t in tasks}:
        parser.error("response IDs must match the fixtures exactly")
    results = []
    for task in tasks:
        row = by_id[task["id"]]
        sql = query_text(tok.decode(row["tokens"], skip_special_tokens=True))
        outcomes = []
        for case in task["cases"]:
            try:
                outcomes.append({"matched_rows": run_case(sql, task["schema"], case)})
            except sqlite3.Error as exc:
                outcomes.append({"error": str(exc)})
        results.append({
            "id": task["id"], "sql": sql, "finish_reason": row["finish_reason"],
            "passed": all(c.get("matched_rows") for c in outcomes), "cases": outcomes,
        })
    print(json.dumps({"passed": sum(r["passed"] for r in results), "tasks": results}, indent=2))


if __name__ == "__main__":
    main()
