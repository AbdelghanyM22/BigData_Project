#!/usr/bin/env python
# coding: utf-8

"""
Phase 3: Distributed Processing & Performance Evaluation
Shared Task: Compute total accident count and average severity per US State.

Engines compared on equivalent workloads and input sizes (10%, 25%, 50%, 100%):
  1. Pandas
  2. Hadoop MapReduce (Hadoop Streaming via mapper.py / combiner.py / reducer.py)
  3. PySpark RDDs
  4. PySpark DataFrames / Spark SQL
"""

import os
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import SparkSession, functions as F

BASE = os.environ.get("BASE", "hdfs://localhost:9000/user/medo/us_accidents")
CLEAN_PATH = os.environ.get("CLEAN_PATH", f"{BASE}/cleaned/accidents_clean")
WORK_DIR = Path("outputs/phase3_bench")
WORK_DIR.mkdir(parents=True, exist_ok=True)
SCRIPT_DIR = Path(__file__).resolve().parent
FRACTIONS = [0.10, 0.25, 0.50, 1.00]


def run_pandas(csv_path: Path):
    t0 = time.perf_counter()
    pdf = pd.read_csv(csv_path)
    res = (
        pdf.groupby("State", as_index=False)
        .agg(accident_count=("Severity", "count"), avg_severity=("Severity", "mean"))
        .sort_values("State")
        .reset_index(drop=True)
    )
    elapsed = time.perf_counter() - t0
    return res, elapsed


def run_pyspark_df(spark: SparkSession, csv_path: str):
    t0 = time.perf_counter()
    sdf = spark.read.csv(csv_path, header=True, inferSchema=True)
    res = (
        sdf.groupBy("State")
        .agg(
            F.count("*").alias("accident_count"),
            F.avg("Severity").alias("avg_severity"),
        )
        .orderBy("State")
        .toPandas()
    )
    elapsed = time.perf_counter() - t0
    return res, elapsed


def run_pyspark_rdd(spark: SparkSession, csv_path: str):
    t0 = time.perf_counter()
    rdd = spark.sparkContext.textFile(csv_path)
    header = rdd.first()
    rows = (
        rdd.filter(lambda line: line != header and "," in line)
        .map(lambda line: line.split(","))
        .filter(lambda parts: len(parts) >= 2)
        .map(lambda parts: (parts[0].strip(), (int(float(parts[1])), 1)))
        .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
        .map(lambda kv: (kv[0], kv[1][1], kv[1][0] / kv[1][1]))
        .collect()
    )
    res = (
        pd.DataFrame(rows, columns=["State", "accident_count", "avg_severity"])
        .sort_values("State")
        .reset_index(drop=True)
    )
    elapsed = time.perf_counter() - t0
    return res, elapsed


def run_mapreduce_streaming(local_csv: Path, hdfs_input: str, hdfs_output: str, use_hdfs: bool):
    """
    Runs Hadoop Streaming on HDFS when Hadoop is available; otherwise runs the exact
    same mapper.py | sort | combiner.py | sort | reducer.py pipeline locally.
    """
    mapper = str(SCRIPT_DIR / "mapper.py")
    combiner = str(SCRIPT_DIR / "combiner.py")
    reducer = str(SCRIPT_DIR / "reducer.py")

    if use_hdfs and shutil.which("hadoop"):
        hadoop_home = os.environ.get("HADOOP_HOME", str(Path.home() / "hadoop"))
        jars = list(Path(hadoop_home).glob("share/hadoop/tools/lib/hadoop-streaming-*.jar"))
        if jars:
            subprocess.run(["hdfs", "dfs", "-rm", "-r", "-f", hdfs_output], check=False)
            t0 = time.perf_counter()
            subprocess.run(
                [
                    "hadoop", "jar", str(jars[0]),
                    "-files", f"{mapper},{combiner},{reducer}",
                    "-mapper", "python3 mapper.py",
                    "-combiner", "python3 combiner.py",
                    "-reducer", "python3 reducer.py",
                    "-input", hdfs_input,
                    "-output", hdfs_output,
                ],
                check=True,
            )
            elapsed = time.perf_counter() - t0
            out = subprocess.check_output(["hdfs", "dfs", "-cat", f"{hdfs_output}/part-*"], text=True)
            rows = [line.split("\t") for line in out.strip().splitlines() if line]
            res = (
                pd.DataFrame(rows, columns=["State", "accident_count", "avg_severity"])
                .assign(
                    accident_count=lambda d: d["accident_count"].astype(int),
                    avg_severity=lambda d: d["avg_severity"].astype(float),
                )
                .sort_values("State")
                .reset_index(drop=True)
            )
            return res, elapsed

    # Local streaming pipeline fallback (same mapper/combiner/reducer scripts)
    t0 = time.perf_counter()
    with open(local_csv, "rb") as fin:
        p_map = subprocess.Popen(["python3", mapper], stdin=fin, stdout=subprocess.PIPE)
        map_lines = sorted(p_map.communicate()[0].decode("utf-8").splitlines())

    p_comb = subprocess.Popen(["python3", combiner], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    comb_out = p_comb.communicate(("\n".join(map_lines) + "\n").encode("utf-8"))[0].decode("utf-8")

    p_red = subprocess.Popen(["python3", reducer], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    red_out = p_red.communicate(comb_out.encode("utf-8"))[0].decode("utf-8")
    elapsed = time.perf_counter() - t0

    rows = [line.split("\t") for line in red_out.strip().splitlines() if line]
    res = (
        pd.DataFrame(rows, columns=["State", "accident_count", "avg_severity"])
        .assign(
            accident_count=lambda d: d["accident_count"].astype(int),
            avg_severity=lambda d: d["avg_severity"].astype(float),
        )
        .sort_values("State")
        .reset_index(drop=True)
    )
    return res, elapsed


def verify_equal(ref: pd.DataFrame, other: pd.DataFrame, name: str):
    assert list(ref["State"]) == list(other["State"]), f"{name}: State mismatch"
    assert list(ref["accident_count"]) == list(other["accident_count"]), f"{name}: count mismatch"
    max_diff = (ref["avg_severity"] - other["avg_severity"]).abs().max()
    assert max_diff < 1e-3, f"{name}: avg_severity diff {max_diff}"


def main():
    spark = (
        SparkSession.builder.appName("US_Accidents_Phase3_Benchmark")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )

    clean_df = spark.read.parquet(CLEAN_PATH).select("State", "Severity").cache()
    total_rows = clean_df.count()
    print(f"Prepared benchmark base dataset: {total_rows:,} rows")

    use_hdfs = BASE.startswith("hdfs://")
    results = []

    for frac in FRACTIONS:
        tag = int(frac * 100)
        sub_df = clean_df if frac == 1.0 else clean_df.sample(withReplacement=False, fraction=frac, seed=42)
        n_rows = sub_df.count()

        # Export equivalent single CSV for fair cross-engine comparison
        local_csv = WORK_DIR / f"state_severity_{tag}.csv"
        sub_df.toPandas().to_csv(local_csv, index=False)

        hdfs_in = f"{BASE}/results/mr_input_{tag}"
        hdfs_out = f"{BASE}/results/mr_output_{tag}"
        spark_csv_path = str(local_csv.resolve())
        if use_hdfs and shutil.which("hdfs"):
            subprocess.run(["hdfs", "dfs", "-rm", "-r", "-f", hdfs_in], check=False)
            subprocess.run(["hdfs", "dfs", "-mkdir", "-p", hdfs_in], check=True)
            subprocess.run(["hdfs", "dfs", "-put", "-f", str(local_csv), f"{hdfs_in}/data.csv"], check=True)
            spark_csv_path = f"{hdfs_in}/data.csv"

        pd_res, t_pd = run_pandas(local_csv)
        mr_res, t_mr = run_mapreduce_streaming(local_csv, f"{hdfs_in}/data.csv", hdfs_out, use_hdfs)
        rdd_res, t_rdd = run_pyspark_rdd(spark, spark_csv_path)
        df_res, t_df = run_pyspark_df(spark, spark_csv_path)

        # Verify exact correctness across all 4 implementations
        verify_equal(pd_res, mr_res, f"MapReduce ({tag}%)")
        verify_equal(pd_res, rdd_res, f"PySpark RDD ({tag}%)")
        verify_equal(pd_res, df_res, f"PySpark DataFrame ({tag}%)")

        results.append({
            "Fraction_pct": tag,
            "Rows": n_rows,
            "Pandas_s": round(t_pd, 3),
            "Hadoop_MapReduce_s": round(t_mr, 3),
            "PySpark_RDD_s": round(t_rdd, 3),
            "PySpark_DataFrame_s": round(t_df, 3),
        })
        print(
            f"[{tag:3d}% | {n_rows:7,d} rows] "
            f"Pandas={t_pd:.2f}s | MapReduce={t_mr:.2f}s | SparkRDD={t_rdd:.2f}s | SparkDF={t_df:.2f}s (OK)"
        )

    bench_df = pd.DataFrame(results)
    print("\n--- Performance Comparison Summary ---")
    print(bench_df.to_string(index=False))
    bench_df.to_csv(WORK_DIR / "benchmark_results.csv", index=False)

    # Scalability chart
    fig, ax = plt.subplots(figsize=(9, 5))
    for col, label in [
        ("Pandas_s", "Pandas"),
        ("Hadoop_MapReduce_s", "Hadoop MapReduce"),
        ("PySpark_RDD_s", "PySpark RDD"),
        ("PySpark_DataFrame_s", "PySpark DataFrame"),
    ]:
        ax.plot(bench_df["Rows"] / 1e3, bench_df[col], marker="o", label=label)
    ax.set_title("Execution Time vs Input Size (State Accident Count & Avg Severity)")
    ax.set_xlabel("Input Size (thousands of rows)")
    ax.set_ylabel("Execution Time (seconds)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(WORK_DIR / "performance_comparison.png", dpi=150)
    plt.close(fig)

    spark.stop()


if __name__ == "__main__":
    main()
