#!/usr/bin/env python
# coding: utf-8

"""
Phase 2: Exploratory Data Analysis (PySpark DataFrames + Spark SQL)
Input:  Cleaned Parquet dataset at {BASE}/cleaned/accidents_clean (996,288 rows, 46 cols)
Output: Summary tables saved to {BASE}/results/eda and figures saved to outputs/eda/
"""

import os
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import SparkSession, functions as F

BASE = os.environ.get("BASE", "hdfs://localhost:9000/user/medo/us_accidents")
CLEAN_PATH = os.environ.get("CLEAN_PATH", f"{BASE}/cleaned/accidents_clean")
RESULTS_DIR = os.environ.get("RESULTS_DIR", f"{BASE}/results/eda")
FIG_DIR = Path("outputs/eda")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def create_spark():
    return (
        SparkSession.builder.appName("US_Accidents_EDA")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )


def main():
    spark = create_spark()
    df = spark.read.parquet(CLEAN_PATH).cache()
    total_rows = df.count()
    print(f"Loaded cleaned dataset: {total_rows:,} rows, {len(df.columns)} columns")
    df.createOrReplaceTempView("accidents")

    # ------------------------------------------------------------------
    # 1. Overall Severity Distribution & Statistical Summary
    # ------------------------------------------------------------------
    severity_df = spark.sql("""
        SELECT
            Severity,
            COUNT(*) AS accident_count,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct,
            ROUND(AVG(Duration_min), 2) AS avg_duration_min,
            ROUND(AVG(Distance_mi), 3) AS avg_distance_mi
        FROM accidents
        GROUP BY Severity
        ORDER BY Severity
    """)
    print("\n--- Severity Distribution ---")
    severity_df.show()

    numeric_cols = [
        "Severity", "Duration_min", "Distance_mi", "Temperature_F",
        "Humidity_pct", "Pressure_in", "Visibility_mi", "Wind_Speed_mph",
        "Precipitation_in", "Road_Feature_Count",
    ]
    print("\n--- Numeric Summary ---")
    df.select(numeric_cols).summary("count", "mean", "stddev", "min", "50%", "max").show()

    # Correlations with Severity
    print("\n--- Pearson Correlation with Severity ---")
    for col_name in numeric_cols[1:]:
        corr_val = df.stat.corr("Severity", col_name)
        print(f"  {col_name:22s}: {corr_val:+.4f}")

    # ------------------------------------------------------------------
    # 2. Q1: Geographic Analysis (Top States, Top Cities, & Region Join)
    # ------------------------------------------------------------------
    region_data = [
        ("CA", "West"), ("OR", "West"), ("WA", "West"), ("NV", "West"), ("ID", "West"),
        ("MT", "West"), ("WY", "West"), ("UT", "West"), ("CO", "West"), ("AZ", "West"), ("NM", "West"),
        ("TX", "South"), ("OK", "South"), ("AR", "South"), ("LA", "South"), ("MS", "South"),
        ("AL", "South"), ("TN", "South"), ("KY", "South"), ("WV", "South"), ("VA", "South"),
        ("NC", "South"), ("SC", "South"), ("GA", "South"), ("FL", "South"), ("MD", "South"),
        ("DE", "South"), ("DC", "South"),
        ("ND", "Midwest"), ("SD", "Midwest"), ("NE", "Midwest"), ("KS", "Midwest"), ("MN", "Midwest"),
        ("IA", "Midwest"), ("MO", "Midwest"), ("WI", "Midwest"), ("IL", "Midwest"), ("MI", "Midwest"),
        ("IN", "Midwest"), ("OH", "Midwest"),
        ("PA", "Northeast"), ("NY", "Northeast"), ("NJ", "Northeast"), ("CT", "Northeast"),
        ("RI", "Northeast"), ("MA", "Northeast"), ("VT", "Northeast"), ("NH", "Northeast"), ("ME", "Northeast"),
    ]
    regions_df = spark.createDataFrame(region_data, ["State", "Region"])

    state_stats = (
        df.groupBy("State")
        .agg(
            F.count("*").alias("accident_count"),
            F.round(F.avg("Severity"), 3).alias("avg_severity"),
            F.round(100.0 * F.avg(F.when(F.col("Severity") >= 3, 1.0).otherwise(0.0)), 2).alias("severe_pct"),
        )
        .join(F.broadcast(regions_df), on="State", how="left")
        .orderBy(F.desc("accident_count"))
    )
    print("\n--- Top 15 States by Accident Count ---")
    state_stats.show(15)

    region_stats = (
        state_stats.groupBy("Region")
        .agg(
            F.sum("accident_count").alias("total_accidents"),
            F.round(F.avg("severe_pct"), 2).alias("avg_state_severe_pct"),
        )
        .orderBy(F.desc("total_accidents"))
    )
    print("\n--- Accidents by US Region (Join) ---")
    region_stats.show()

    top_cities = spark.sql("""
        SELECT City, State, COUNT(*) AS accident_count, ROUND(AVG(Severity), 3) AS avg_severity
        FROM accidents
        WHERE City != 'Unknown'
        GROUP BY City, State
        ORDER BY accident_count DESC
        LIMIT 15
    """)
    print("\n--- Top 15 Cities by Accident Count ---")
    top_cities.show(15, truncate=False)

    # Plot Top 15 States
    top_states_pd = state_stats.limit(15).toPandas().sort_values("accident_count")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_states_pd["State"], top_states_pd["accident_count"], color="#2b6cb0")
    ax.set_title("Top 15 US States by Reported Accidents (13% Sample)")
    ax.set_xlabel("Accident Count")
    ax.set_ylabel("State")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "top_15_states.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. Q2 & Q8: Temporal Patterns (Hour, Day of Week, Month, Year)
    # ------------------------------------------------------------------
    hourly = spark.sql("""
        SELECT
            Hour,
            COUNT(*) AS accident_count,
            ROUND(100.0 * AVG(CASE WHEN Severity >= 3 THEN 1.0 ELSE 0.0 END), 2) AS severe_pct
        FROM accidents
        GROUP BY Hour
        ORDER BY Hour
    """).toPandas()

    dow_names = {1: "Sun", 2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri", 7: "Sat"}
    by_dow = (
        df.groupBy("Day_of_Week")
        .agg(
            F.count("*").alias("accident_count"),
            F.round(F.avg("Severity"), 3).alias("avg_severity"),
        )
        .orderBy("Day_of_Week")
        .toPandas()
    )
    by_dow["Day"] = by_dow["Day_of_Week"].map(dow_names)

    by_month = (
        df.groupBy("Month")
        .agg(F.count("*").alias("accident_count"))
        .orderBy("Month")
        .toPandas()
    )

    by_year = (
        df.groupBy("Year")
        .agg(
            F.count("*").alias("accident_count"),
            F.round(F.avg("Severity"), 3).alias("avg_severity"),
        )
        .orderBy("Year")
        .toPandas()
    )
    print("\n--- Accidents by Year ---")
    print(by_year.to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].plot(hourly["Hour"], hourly["accident_count"], marker="o", color="#2b6cb0")
    axes[0, 0].set_title("Accidents by Hour of Day")
    axes[0, 0].set_xlabel("Hour (0-23)")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].bar(by_dow["Day"], by_dow["accident_count"], color="#3182ce")
    axes[0, 1].set_title("Accidents by Day of Week")
    axes[0, 1].set_ylabel("Count")

    axes[1, 0].bar(by_month["Month"], by_month["accident_count"], color="#4299e1")
    axes[1, 0].set_title("Accidents by Month")
    axes[1, 0].set_xlabel("Month")
    axes[1, 0].set_ylabel("Count")

    axes[1, 1].bar(by_year["Year"].astype(str), by_year["accident_count"], color="#2c5282")
    axes[1, 1].set_title("Accidents by Year (2016-2023)")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "temporal_patterns.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Q3: Weather Conditions vs Severity
    # ------------------------------------------------------------------
    weather_stats = spark.sql("""
        SELECT
            Weather_Group,
            COUNT(*) AS accident_count,
            ROUND(AVG(Severity), 3) AS avg_severity,
            ROUND(100.0 * AVG(CASE WHEN Severity >= 3 THEN 1.0 ELSE 0.0 END), 2) AS severe_pct,
            ROUND(AVG(Visibility_mi), 2) AS avg_visibility_mi
        FROM accidents
        GROUP BY Weather_Group
        ORDER BY accident_count DESC
    """)
    print("\n--- Weather Group vs Severity ---")
    weather_stats.show()

    weather_pd = weather_stats.toPandas().sort_values("severe_pct")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(weather_pd["Weather_Group"], weather_pd["severe_pct"], color="#dd6b20")
    ax.set_title("High-Severity Rate (Severity 3-4 %) by Weather Group")
    ax.set_xlabel("Severe Accidents (%)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "weather_severity.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 5. Q4: Road Infrastructure Features vs Count & Severity
    # ------------------------------------------------------------------
    road_cols = [
        "Traffic_Signal", "Junction", "Crossing", "Stop",
        "Station", "Amenity", "Railway", "Give_Way", "No_Exit", "Bump",
    ]
    road_rows = []
    for rc in road_cols:
        stats = (
            df.filter(F.col(rc) == True)
            .agg(
                F.count("*").alias("cnt"),
                F.avg("Severity").alias("avg_sev"),
                F.avg(F.when(F.col("Severity") >= 3, 1.0).otherwise(0.0)).alias("sev_rate"),
            )
            .first()
        )
        road_rows.append({
            "Feature": rc,
            "Count": int(stats["cnt"]),
            "Share_pct": round(100.0 * stats["cnt"] / total_rows, 2),
            "Avg_Severity": round(float(stats["avg_sev"] or 0.0), 3),
            "Severe_3_4_pct": round(100.0 * float(stats["sev_rate"] or 0.0), 2),
        })
    road_pd = pd.DataFrame(road_rows).sort_values("Count", ascending=False)
    print("\n--- Road Infrastructure Features ---")
    print(road_pd.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 5))
    plot_road = road_pd.sort_values("Count")
    ax.barh(plot_road["Feature"], plot_road["Count"], color="#38a169")
    ax.set_title("Accidents Near Road Infrastructure Features")
    ax.set_xlabel("Accident Count")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "road_features.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 6. Q7: Day vs Night Comparison
    # ------------------------------------------------------------------
    day_night = spark.sql("""
        SELECT
            Sunrise_Sunset,
            COUNT(*) AS accident_count,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct,
            ROUND(AVG(Severity), 3) AS avg_severity,
            ROUND(100.0 * AVG(CASE WHEN Severity >= 3 THEN 1.0 ELSE 0.0 END), 2) AS severe_pct
        FROM accidents
        WHERE Sunrise_Sunset IN ('Day', 'Night')
        GROUP BY Sunrise_Sunset
        ORDER BY accident_count DESC
    """)
    print("\n--- Day vs Night ---")
    day_night.show()

    # Save key EDA outputs back to HDFS / results directory
    state_stats.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{RESULTS_DIR}/state_stats")
    weather_stats.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{RESULTS_DIR}/weather_stats")
    print(f"\nSaved EDA summary tables to {RESULTS_DIR} and figures to {FIG_DIR}")

    spark.stop()


if __name__ == "__main__":
    main()
