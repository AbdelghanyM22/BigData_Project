#!/usr/bin/env python3
"""
US Accidents - PySpark benchmark: RDD vs DataFrame vs Spark SQL (vs Pandas / Hadoop)
====================================================================================

الجزء الخاص بك:
  1) تنفيذ نفس المهمة بـ PySpark RDDs
  2) تنفيذها بـ PySpark DataFrames و Spark SQL
  3) قياس Execution Time لكل طريقة
  4) مقارنة النتائج مع Hadoop و Pandas
  5) تجهيز Comparison Tables و Charts

الاستعلامات (نفس المنطق في كل الطرق):
  Q1  عدد الحوادث لكل ولاية                         (group by + count)
  Q2  متوسط Severity و Duration لكل Weather_Group   (group by + avg, مع تجاهل null)
  Q3  عدد الحوادث لكل (Season, Severity)            (group by بمفتاحين)
  Q4  أعلى 10 مدن في الحوادث الخطيرة Severity>=3    (filter + group + sort + top-N)

الاستخدام:
  python spark_benchmark.py --data /path/to/parquet_folder
  python spark_benchmark.py --data "part1/*.parquet" "part2/*.parquet" --runs 5
  python spark_benchmark.py --data data/ --hadoop-times hadoop_times.json

  حيث hadoop_times.json شكله:  {"Q1": 41.2, "Q2": 44.0, "Q3": 40.5, "Q4": 52.3}
  (الأزمنة بالثواني من زمايلك. لو الملف مش موجود الأعمدة هتتكتب N/A ومش هتظهر في الرسم)

المخرجات (في فولدر --out، الافتراضي benchmark_output):
  timings_raw.csv, comparison_query_times.csv, comparison_summary.csv,
  results_Q1..Q4.csv, comparison_tables.md,
  chart_query_times.png, chart_total_time.png, chart_speedup_vs_pandas.png
"""
import argparse
import glob
import json
import operator
import os
import statistics
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

QUERIES = ["Q1", "Q2", "Q3", "Q4"]
QUERY_DESC = {
    "Q1": "Count accidents per State",
    "Q2": "Avg Severity & Duration per Weather_Group",
    "Q3": "Count per (Season, Severity)",
    "Q4": "Top 10 cities, Severity >= 3",
}
METHODS = ["Hadoop", "Pandas", "RDD", "DataFrame", "SparkSQL"]
COLS = ["State", "Severity", "Duration_min", "Weather_Group", "Season", "City"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def resolve_paths(patterns):
    files = []
    for p in patterns:
        if os.path.isdir(p):
            files += glob.glob(os.path.join(p, "**", "*.parquet"), recursive=True)
        else:
            files += glob.glob(p, recursive=True)
    files = sorted(set(files))
    if not files:
        sys.exit("No parquet files found for: %s" % patterns)
    return files


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def norm(rows):
    """Normalise a result (list of tuples) so different engines can be compared."""
    out = []
    for r in rows:
        out.append(tuple(round(x, 4) if isinstance(x, float) else x for x in r))
    return sorted(out, key=lambda t: tuple(str(v) for v in t))


def same(a, b, tol=1e-3):
    a, b = norm(a), norm(b)
    if len(a) != len(b):
        return False
    for ra, rb in zip(a, b):
        if len(ra) != len(rb):
            return False
        for x, y in zip(ra, rb):
            if isinstance(x, float) or isinstance(y, float):
                if abs(float(x) - float(y)) > tol:
                    return False
            elif x != y:
                return False
    return True


# --------------------------------------------------------------------------- #
# Pandas
# --------------------------------------------------------------------------- #
def pandas_load(files):
    return pd.concat((pd.read_parquet(f, columns=COLS) for f in files), ignore_index=True)


def pandas_queries(pdf):
    def q1():
        s = pdf.groupby("State").size().reset_index(name="cnt")
        return list(s.itertuples(index=False, name=None))

    def q2():
        g = pdf.groupby("Weather_Group").agg(
            n=("Severity", "size"),
            avg_sev=("Severity", "mean"),
            avg_dur=("Duration_min", "mean"),
        )
        return [(k, int(r.n), float(r.avg_sev), float(r.avg_dur)) for k, r in g.iterrows()]

    def q3():
        s = pdf.groupby(["Season", "Severity"]).size().reset_index(name="cnt")
        return list(s.itertuples(index=False, name=None))

    def q4():
        s = (
            pdf[pdf["Severity"] >= 3]
            .groupby("City")
            .size()
            .reset_index(name="cnt")
            .sort_values(["cnt", "City"], ascending=[False, True])
            .head(10)
        )
        return list(s.itertuples(index=False, name=None))

    return {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4}


# --------------------------------------------------------------------------- #
# RDD
# --------------------------------------------------------------------------- #
def rdd_queries(rdd):
    """rdd rows are tuples in COLS order: State, Severity, Duration, WGroup, Season, City"""

    def q1():
        return rdd.map(lambda r: (r[0], 1)).reduceByKey(operator.add).collect()

    def q2():
        # value = (count, sev_sum, sev_n, dur_sum, dur_n)  -> avg ignores nulls like SQL/Pandas
        def to_val(r):
            sev, dur = r[1], r[2]
            return (1,
                    float(sev) if sev is not None else 0.0, 1 if sev is not None else 0,
                    float(dur) if dur is not None else 0.0, 1 if dur is not None else 0)

        def merge(a, b):
            return tuple(x + y for x, y in zip(a, b))

        agg = rdd.map(lambda r: (r[3], to_val(r))).reduceByKey(merge).collect()
        return [(k, v[0],
                 v[1] / v[2] if v[2] else None,
                 v[3] / v[4] if v[4] else None) for k, v in agg]

    def q3():
        return (rdd.map(lambda r: ((r[4], r[1]), 1))
                .reduceByKey(operator.add)
                .map(lambda kv: (kv[0][0], kv[0][1], kv[1]))
                .collect())

    def q4():
        return (rdd.filter(lambda r: r[1] is not None and r[1] >= 3)
                .map(lambda r: (r[5], 1))
                .reduceByKey(operator.add)
                .takeOrdered(10, key=lambda kv: (-kv[1], kv[0])))

    return {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4}


# --------------------------------------------------------------------------- #
# DataFrame
# --------------------------------------------------------------------------- #
def df_queries(df):
    def q1():
        return [tuple(r) for r in df.groupBy("State").count().collect()]

    def q2():
        out = df.groupBy("Weather_Group").agg(
            F.count(F.lit(1)).alias("n"),
            F.avg("Severity").alias("avg_sev"),
            F.avg("Duration_min").alias("avg_dur"),
        )
        return [tuple(r) for r in out.collect()]

    def q3():
        return [tuple(r) for r in df.groupBy("Season", "Severity").count().collect()]

    def q4():
        out = (df.filter(F.col("Severity") >= 3)
               .groupBy("City").count()
               .orderBy(F.col("count").desc(), F.col("City").asc())
               .limit(10))
        return [tuple(r) for r in out.collect()]

    return {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4}


# --------------------------------------------------------------------------- #
# Spark SQL
# --------------------------------------------------------------------------- #
SQL = {
    "Q1": "SELECT State, COUNT(*) AS cnt FROM accidents GROUP BY State",
    "Q2": """SELECT Weather_Group, COUNT(*) AS n, AVG(Severity) AS avg_sev,
                    AVG(Duration_min) AS avg_dur
             FROM accidents GROUP BY Weather_Group""",
    "Q3": "SELECT Season, Severity, COUNT(*) AS cnt FROM accidents GROUP BY Season, Severity",
    "Q4": """SELECT City, COUNT(*) AS cnt FROM accidents
             WHERE Severity >= 3 GROUP BY City
             ORDER BY cnt DESC, City ASC LIMIT 10""",
}


def sql_queries(spark):
    def make(q):
        return lambda: [tuple(r) for r in spark.sql(SQL[q]).collect()]
    return {q: make(q) for q in QUERIES}


# --------------------------------------------------------------------------- #
# benchmark driver
# --------------------------------------------------------------------------- #
def bench(funcs, runs, warmup=1, label=""):
    """returns {query: (list_of_times, result_of_last_run)}"""
    res = {}
    for q in QUERIES:
        print("  [%s] %s warm-up ..." % (label, q), flush=True)
        for _ in range(warmup):
            funcs[q]()
        times, out = [], None
        for i in range(runs):
            out, t = timed(funcs[q])
            times.append(t)
            print("  [%s] %s run %d/%d: %.3fs" % (label, q, i + 1, runs, t), flush=True)
        res[q] = (times, out)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="folder(s) or glob(s) of parquet files")
    ap.add_argument("--runs", type=int, default=3, help="timed runs per query (default 3)")
    ap.add_argument("--out", default="benchmark_output")
    ap.add_argument("--master", default="local[*]")
    ap.add_argument("--driver-memory", default="4g")
    ap.add_argument("--hadoop-times", default=None, help="JSON file {Q1: sec, ...} from the Hadoop teammate")
    args = ap.parse_args()

    # make Spark workers use the SAME python as this script (important on Windows / venvs)
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    os.makedirs(args.out, exist_ok=True)
    files = resolve_paths(args.data)
    print("Parquet files: %d" % len(files))

    hadoop = {}
    if args.hadoop_times and os.path.exists(args.hadoop_times):
        with open(args.hadoop_times) as fh:
            hadoop = {k: float(v) for k, v in json.load(fh).items()}
        print("Loaded Hadoop times:", hadoop)
    else:
        print("No Hadoop times supplied -> Hadoop column will be N/A")

    spark = (SparkSession.builder.appName("US-Accidents-Benchmark")
             .master(args.master)
             .config("spark.driver.memory", args.driver_memory)
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    all_times = {}     # method -> {Q: [times]}
    all_results = {}   # method -> {Q: rows}
    load_time = {}

    # ---------------- Pandas ----------------
    pdf, t = timed(lambda: pandas_load(files))
    load_time["Pandas"] = t
    print("Pandas rows: %d  load %.2fs" % (len(pdf), t))
    r = bench(pandas_queries(pdf), args.runs, label="Pandas")
    all_times["Pandas"] = {q: r[q][0] for q in QUERIES}
    all_results["Pandas"] = {q: r[q][1] for q in QUERIES}
    del pdf

    # ---------------- Spark load (shared source for RDD / DF / SQL) ----------------
    def spark_load():
        df = spark.read.parquet(*files).select(*COLS).cache()
        n = df.count()  # materialise the cache
        return df, n

    (df, n_rows), t = timed(spark_load)
    load_time["DataFrame"] = load_time["SparkSQL"] = t
    print("Spark rows: %d  load+cache %.2fs" % (n_rows, t))

    # ---------------- DataFrame ----------------
    r = bench(df_queries(df), args.runs, label="DataFrame")
    all_times["DataFrame"] = {q: r[q][0] for q in QUERIES}
    all_results["DataFrame"] = {q: r[q][1] for q in QUERIES}

    # ---------------- Spark SQL ----------------
    df.createOrReplaceTempView("accidents")
    r = bench(sql_queries(spark), args.runs, label="SparkSQL")
    all_times["SparkSQL"] = {q: r[q][0] for q in QUERIES}
    all_results["SparkSQL"] = {q: r[q][1] for q in QUERIES}

    # ---------------- RDD ----------------
    print("RDD phase (slowest: Python workers; can take minutes on Windows - do NOT press Ctrl+C)", flush=True)
    def rdd_load():
        rdd = df.rdd.map(tuple).cache()
        rdd.count()
        return rdd

    rdd, t = timed(rdd_load)
    load_time["RDD"] = t + load_time["DataFrame"]  # RDD is built on top of the loaded data
    r = bench(rdd_queries(rdd), args.runs, label="RDD")
    all_times["RDD"] = {q: r[q][0] for q in QUERIES}
    all_results["RDD"] = {q: r[q][1] for q in QUERIES}

    # ---------------- correctness check ----------------
    print("\nCorrectness check (every method vs Pandas):")
    ok_all = True
    for q in QUERIES:
        for m in ("RDD", "DataFrame", "SparkSQL"):
            ok = same(all_results[m][q], all_results["Pandas"][q])
            ok_all &= ok
            print("  %s %-9s %s" % (q, m, "OK" if ok else "MISMATCH"))
    if not ok_all:
        print("WARNING: some results differ!")

    # ---------------- tables ----------------
    raw = []
    for m, d in all_times.items():
        for q, ts in d.items():
            for i, x in enumerate(ts, 1):
                raw.append({"method": m, "query": q, "run": i, "seconds": x})
    pd.DataFrame(raw).to_csv(os.path.join(args.out, "timings_raw.csv"), index=False)

    mean_tbl = pd.DataFrame(index=QUERIES, columns=METHODS, dtype=float)
    std_tbl = pd.DataFrame(index=QUERIES, columns=METHODS, dtype=float)
    for q in QUERIES:
        for m in METHODS:
            if m == "Hadoop":
                mean_tbl.loc[q, m] = hadoop.get(q)
            else:
                ts = all_times[m][q]
                mean_tbl.loc[q, m] = statistics.mean(ts)
                std_tbl.loc[q, m] = statistics.stdev(ts) if len(ts) > 1 else 0.0
    mean_tbl.index.name = "Query"
    mean_tbl.round(4).to_csv(os.path.join(args.out, "comparison_query_times.csv"))

    summary = pd.DataFrame(index=METHODS)
    summary["Load_time_s"] = [load_time.get(m) for m in METHODS]
    summary["Queries_total_s"] = [mean_tbl[m].sum() if mean_tbl[m].notna().all() else None for m in METHODS]
    summary["End_to_end_s"] = summary["Load_time_s"] + summary["Queries_total_s"]
    summary["Speedup_vs_Pandas"] = summary["Queries_total_s"].rdiv(summary.loc["Pandas", "Queries_total_s"])
    summary.index.name = "Method"
    summary.round(4).to_csv(os.path.join(args.out, "comparison_summary.csv"))

    # actual query outputs (from DataFrame engine) for the report
    fmt = {
        "Q1": ["State", "cnt"], "Q2": ["Weather_Group", "n", "avg_severity", "avg_duration_min"],
        "Q3": ["Season", "Severity", "cnt"], "Q4": ["City", "cnt"],
    }
    for q in QUERIES:
        out = pd.DataFrame(norm(all_results["DataFrame"][q]), columns=fmt[q])
        if q in ("Q1", "Q4"):
            out = out.sort_values(["cnt"] + ([fmt[q][0]] if q == "Q4" else []),
                                  ascending=[False] + ([True] if q == "Q4" else []))
        out.to_csv(os.path.join(args.out, "results_%s.csv" % q), index=False)

    # markdown
    def md(df_):
        d = df_.copy()
        d = d.map(lambda v: "N/A" if pd.isna(v) else ("%.3f" % v if isinstance(v, float) else v)) \
            if hasattr(d, "map") else d.applymap(lambda v: "N/A" if pd.isna(v) else ("%.3f" % v if isinstance(v, float) else v))
        cols = [d.index.name or ""] + list(d.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for idx, row in d.iterrows():
            lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row]) + " |")
        return "\n".join(lines)

    with open(os.path.join(args.out, "comparison_tables.md"), "w", encoding="utf-8") as fh:
        fh.write("# US Accidents benchmark (%d rows, %d runs, mean seconds)\n\n" % (n_rows, args.runs))
        fh.write("## Per-query execution time (s)\n\n" + md(mean_tbl) + "\n\n")
        fh.write("## Summary\n\n" + md(summary) + "\n\n")
        fh.write("Queries:\n" + "\n".join("- %s: %s" % (q, QUERY_DESC[q]) for q in QUERIES) + "\n")

    print("\nPer-query mean time (s):")
    print(mean_tbl.round(3).to_string(na_rep="N/A"))
    print("\nSummary:")
    print(summary.round(3).to_string(na_rep="N/A"))

    # ---------------- charts ----------------
    colors = {"Hadoop": "#8a8a8a", "Pandas": "#2a9d8f", "RDD": "#e76f51",
              "DataFrame": "#264653", "SparkSQL": "#e9c46a"}
    present = [m for m in METHODS if mean_tbl[m].notna().any()]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    w = 0.8 / len(present)
    for i, m in enumerate(present):
        xs = [j + i * w for j in range(len(QUERIES))]
        vals = [mean_tbl.loc[q, m] if pd.notna(mean_tbl.loc[q, m]) else 0 for q in QUERIES]
        err = [std_tbl.loc[q, m] if m in std_tbl and pd.notna(std_tbl.loc[q, m]) else 0 for q in QUERIES]
        bars = ax.bar(xs, vals, w, label=m, color=colors[m], yerr=err, capsize=3)
        for b, v in zip(bars, vals):
            if v:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), "%.2f" % v,
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks([j + w * (len(present) - 1) / 2 for j in range(len(QUERIES))])
    ax.set_xticklabels(["%s\n%s" % (q, QUERY_DESC[q]) for q in QUERIES], fontsize=8)
    ax.set_ylabel("Execution time (seconds, mean of %d runs)" % args.runs)
    ax.set_title("Query execution time per method")
    if max(mean_tbl.max()) / max(1e-9, mean_tbl.replace(0, float('nan')).min().min()) > 50:
        ax.set_yscale("log")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "chart_query_times.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    tot = summary["End_to_end_s"].dropna()
    bars = ax.bar(tot.index, tot.values, color=[colors[m] for m in tot.index])
    for b, v in zip(bars, tot.values):
        ax.text(b.get_x() + b.get_width() / 2, v, "%.2fs" % v, ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Seconds (load + all 4 queries)")
    ax.set_title("End-to-end time (data loading + queries)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "chart_total_time.png"), dpi=160)
    plt.close(fig)

    sp = summary["Speedup_vs_Pandas"].dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(sp.index, sp.values, color=[colors[m] for m in sp.index])
    ax.axhline(1, color="k", lw=0.8, ls="--")
    for b, v in zip(bars, sp.values):
        ax.text(b.get_x() + b.get_width() / 2, v, "%.2fx" % v, ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Speedup vs Pandas (>1 = faster)")
    ax.set_title("Query-time speedup relative to Pandas")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "chart_speedup_vs_pandas.png"), dpi=160)
    plt.close(fig)

    print("\nDone. Outputs in: %s" % os.path.abspath(args.out))
    spark.stop()


if __name__ == "__main__":
    main()
