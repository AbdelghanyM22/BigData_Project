#!/usr/bin/env python
# coding: utf-8

"""
Phase 4: Advanced Analytics — Accident Severity Prediction (PySpark MLlib)
Target: Multi-class Severity (1, 2, 3, 4 -> label 0, 1, 2, 3)

Leakage prevention:
  Excludes Duration_min, End_Time, and Distance_mi because they are only known
  after an accident concludes.

Models compared:
  1. Logistic Regression (multinomial, class-weighted)
  2. Decision Tree Classifier (class-weighted)
  3. Random Forest Classifier (class-weighted)
"""

import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import SparkSession, functions as F

BASE = os.environ.get("BASE", "hdfs://localhost:9000/user/medo/us_accidents")
CLEAN_PATH = os.environ.get("CLEAN_PATH", f"{BASE}/cleaned/accidents_clean")
OUT_DIR = Path("outputs/ml")
OUT_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_COLS = [
    "Start_Lat", "Start_Lng", "Temperature_F", "Humidity_pct",
    "Pressure_in", "Visibility_mi", "Wind_Speed_mph", "Precipitation_in",
    "Precipitation_Missing", "Year", "Month", "Hour", "Day_of_Week",
    "Is_Weekend", "Is_Rush_Hour", "Road_Feature_Count",
]

BOOL_ROAD_COLS = [
    "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit",
    "Railway", "Roundabout", "Station", "Stop", "Traffic_Calming", "Traffic_Signal",
]

CATEGORICAL_COLS = [
    "State", "Timezone", "Wind_Direction", "Sunrise_Sunset", "Season", "Weather_Group",
]


def add_class_weights(train_df):
    """Compute balanced inverse-frequency class weights on the training split only."""
    counts = train_df.groupBy("label").count().collect()
    total = sum(r["count"] for r in counts)
    n_classes = len(counts)
    weights = {r["label"]: total / (n_classes * r["count"]) for r in counts}
    print("Training class weights:", {int(k) + 1: round(v, 3) for k, v in sorted(weights.items())})

    expr = None
    for lbl, w in weights.items():
        cond = F.col("label") == F.lit(lbl)
        expr = F.when(cond, F.lit(float(w))) if expr is None else expr.when(cond, F.lit(float(w)))
    return train_df.withColumn("classWeight", expr.otherwise(F.lit(1.0)))


def evaluate_predictions(pred_df, model_name: str):
    metrics = {"Model": model_name}
    for metric_name, col_key in [
        ("accuracy", "Accuracy"),
        ("weightedPrecision", "Weighted_Precision"),
        ("weightedRecall", "Weighted_Recall"),
        ("f1", "Weighted_F1"),
    ]:
        ev = MulticlassClassificationEvaluator(
            labelCol="label", predictionCol="prediction", metricName=metric_name
        )
        metrics[col_key] = round(float(ev.evaluate(pred_df)), 4)

    # Confusion matrix & Macro F1
    cm_rows = pred_df.groupBy("label", "prediction").count().collect()
    cm = np.zeros((4, 4), dtype=int)
    for r in cm_rows:
        cm[int(r["label"]), int(r["prediction"])] = int(r["count"])

    per_class_f1 = []
    for i in range(4):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class_f1.append(f1)
    metrics["Macro_F1"] = round(float(np.mean(per_class_f1)), 4)

    return metrics, cm


def plot_confusion_matrix(cm: np.ndarray, title: str, out_path: Path):
    labels = ["Sev 1", "Sev 2", "Sev 3", "Sev 4"]
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(4):
        for j in range(4):
            ax.text(
                j, i, f"{cm[i, j]:,}\n({cm_norm[i, j]*100:.1f}%)",
                ha="center", va="center",
                color="white" if cm_norm[i, j] > 0.5 else "black",
                fontsize=8,
            )
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def extract_feature_names(pred_df, features_col="raw_features"):
    meta = pred_df.schema[features_col].metadata.get("ml_attr", {}).get("attrs", {})
    names = []
    for attr_type in ("numeric", "binary", "nominal"):
        for entry in meta.get(attr_type, []):
            names.append((entry["idx"], entry["name"]))
    return [name for _, name in sorted(names)]


def main():
    spark = (
        SparkSession.builder.appName("US_Accidents_MLlib_Severity")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )

    df = spark.read.parquet(CLEAN_PATH)

    # Cast boolean road features to integer and create 0-indexed label
    for bc in BOOL_ROAD_COLS:
        df = df.withColumn(bc, F.col(bc).cast("int"))
    df = df.withColumn("label", (F.col("Severity") - F.lit(1)).cast("double"))

    keep_cols = ["label"] + NUMERIC_COLS + BOOL_ROAD_COLS + CATEGORICAL_COLS
    df = df.select(keep_cols)

    # 80/20 train-test split
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    train_df = add_class_weights(train_df).cache()
    test_df = test_df.cache()
    print(f"Train rows: {train_df.count():,} | Test rows: {test_df.count():,}")

    # Feature preprocessing stages
    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in CATEGORICAL_COLS
    ]
    encoder = OneHotEncoder(
        inputCols=[f"{c}_idx" for c in CATEGORICAL_COLS],
        outputCols=[f"{c}_ohe" for c in CATEGORICAL_COLS],
        handleInvalid="keep",
    )
    assembler = VectorAssembler(
        inputCols=NUMERIC_COLS + BOOL_ROAD_COLS + [f"{c}_ohe" for c in CATEGORICAL_COLS],
        outputCol="raw_features",
        handleInvalid="skip",
    )
    scaler = StandardScaler(
        inputCol="raw_features", outputCol="scaled_features", withStd=True, withMean=False
    )

    prep_pipeline = Pipeline(stages=indexers + [encoder, assembler, scaler])
    prep_model = prep_pipeline.fit(train_df)
    train_prep = prep_model.transform(train_df).cache()
    test_prep = prep_model.transform(test_df).cache()

    models = [
        (
            "Logistic Regression",
            LogisticRegression(
                featuresCol="scaled_features",
                labelCol="label",
                weightCol="classWeight",
                maxIter=50,
                regParam=0.05,
                family="multinomial",
            ),
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(
                featuresCol="raw_features",
                labelCol="label",
                weightCol="classWeight",
                maxDepth=10,
                seed=42,
            ),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                featuresCol="raw_features",
                labelCol="label",
                weightCol="classWeight",
                numTrees=60,
                maxDepth=12,
                subsamplingRate=0.8,
                seed=42,
            ),
        ),
    ]

    summary_rows = []
    rf_model = None
    rf_preds = None

    for name, clf in models:
        t0 = time.perf_counter()
        fitted = clf.fit(train_prep)
        train_sec = time.perf_counter() - t0
        preds = fitted.transform(test_prep)
        metrics, cm = evaluate_predictions(preds, name)
        metrics["Train_Time_s"] = round(train_sec, 2)
        summary_rows.append(metrics)

        print(f"\n=== {name} ({train_sec:.1f}s) ===")
        for k, v in metrics.items():
            if k != "Model":
                print(f"  {k:20s}: {v}")

        slug = name.lower().replace(" ", "_")
        plot_confusion_matrix(cm, f"{name} — Confusion Matrix", OUT_DIR / f"cm_{slug}.png")

        if name == "Random Forest":
            rf_model = fitted
            rf_preds = preds

    results_df = pd.DataFrame(summary_rows)
    print("\n--- Model Comparison Summary ---")
    print(results_df.to_string(index=False))
    results_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    # Feature importance from Random Forest
    if rf_model is not None and rf_preds is not None:
        feat_names = extract_feature_names(rf_preds, "raw_features")
        importances = rf_model.featureImportances.toArray()
        fi_df = (
            pd.DataFrame({"Feature": feat_names, "Importance": importances})
            .sort_values("Importance", ascending=False)
            .head(15)
        )
        print("\n--- Top 15 Feature Importances (Random Forest) ---")
        print(fi_df.to_string(index=False))
        fi_df.to_csv(OUT_DIR / "rf_feature_importance.csv", index=False)

        fig, ax = plt.subplots(figsize=(9, 6))
        plot_fi = fi_df.sort_values("Importance")
        ax.barh(plot_fi["Feature"], plot_fi["Importance"], color="#2b6cb0")
        ax.set_title("Top 15 Predictors of Accident Severity (Random Forest)")
        ax.set_xlabel("Feature Importance")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "rf_feature_importance.png", dpi=150)
        plt.close(fig)

    spark.stop()


if __name__ == "__main__":
    main()
