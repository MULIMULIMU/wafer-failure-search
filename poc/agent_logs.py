"""Query the agent's step-level logs with SQL (DuckDB reads the JSONL files directly).

  python agent_logs.py <tag>                 failure-mode table per agent version
  python agent_logs.py <tag> --sql "..."     any query; the logs are the view `steps`

Each row of `steps` is one agent decision: model, method, seed, wafer_id, true, version, step,
action ('propose' | 'shrink'), parse_ok, retried, candidates, padded, duplicates, tool,
tool_on_failure, tool_queries, queries, valid, failures, best_before, best_after, improved,
tokens_in, tokens_out, seconds, remaining_before.

Failure modes counted (agent as the system under test):
  invalid proposals   proposed settings that broke a validity rule
  duplicates          settings proposed again
  stalls              runs of 3 or more consecutive decisions without improving the best failure
  tool misuse         shrink called on a setting that had not failed
  format errors       replies that could not be used even after one retry
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import duckdb

from wafer import ROOT

SEARCH = ROOT / "results" / "search"

FAILURE_MODES = """
WITH s AS (
    SELECT *,
           -- a stall run restarts every time the best failure improves
           SUM(CASE WHEN improved THEN 1 ELSE 0 END)
               OVER (PARTITION BY method, seed, wafer_id ORDER BY step) AS run_id
    FROM steps
),
stalls AS (
    SELECT method, seed, wafer_id, run_id, COUNT(*) AS length
    FROM s
    WHERE NOT improved
    GROUP BY method, seed, wafer_id, run_id
    HAVING COUNT(*) >= 3
)
SELECT
    st.method,
    COUNT(*)                                                         AS decisions,
    SUM(st.queries)                                                  AS queries,
    ROUND(1 - SUM(st.valid) / SUM(st.queries), 3)                    AS invalid_share,
    SUM(COALESCE(st.duplicates, 0))                                  AS duplicates,
    (SELECT COUNT(*) FROM stalls x WHERE x.method = st.method)       AS stalls,
    SUM(CASE WHEN st.tool = 'shrink' AND NOT st.tool_on_failure THEN 1 ELSE 0 END) AS tool_misuse,
    SUM(CASE WHEN st.tool = 'shrink' THEN 1 ELSE 0 END)              AS tool_calls,
    SUM(CASE WHEN NOT st.parse_ok THEN 1 ELSE 0 END)                 AS format_errors,
    SUM(CASE WHEN st.retried THEN 1 ELSE 0 END)                      AS retries,
    SUM(st.tokens_in + st.tokens_out)                                AS tokens,
    ROUND(SUM(st.seconds), 1)                                        AS seconds
FROM steps st
GROUP BY st.method
ORDER BY st.method
"""


def connect(tag=None, files=None):
    files = files or sorted(SEARCH.glob(f"agent_steps_seed0_{tag}_*.jsonl"))
    if not files:
        raise SystemExit(f"no step logs for tag {tag!r} in {SEARCH}")
    con = duckdb.connect()
    paths = ", ".join(f"'{f.as_posix()}'" for f in files)
    con.execute(f"CREATE VIEW steps AS SELECT * FROM read_json_auto([{paths}], union_by_name = true)")
    return con


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--sql", default=FAILURE_MODES)
    args = ap.parse_args()
    print(connect(args.tag).sql(args.sql).df().to_string(index=False))


if __name__ == "__main__":
    main()
