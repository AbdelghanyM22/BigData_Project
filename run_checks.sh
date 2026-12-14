#!/usr/bin/env bash
# Run from the root of the BigData_Project repo inside WSL:
#   bash run_checks.sh
# All output is saved in the logs/ folder.
set -u
mkdir -p logs

echo "== 1) Start HDFS =="
start-dfs.sh
jps | tee logs/01_jps.txt

echo "== 2) HDFS storage structure =="
hdfs dfs -ls -R -h /user/medo/us_accidents | tee logs/02_hdfs_structure.txt
hdfs fsck /user/medo/us_accidents/raw/us_accidents_sample.csv -files -blocks | tee logs/03_hdfs_fsck.txt

echo "== 3) Phase 3: Pandas vs Hadoop MapReduce vs RDD vs DataFrame (real Hadoop) =="
python3 phase3_processing/04_performance_comparison.py 2>&1 | tee logs/04_phase3_benchmark.txt

echo "== 4) Hadoop Streaming job on the full input =="
bash phase3_processing/run_hadoop_streaming.sh 2>&1 | tee logs/05_hadoop_streaming.txt

echo "== 5) Re-run EDA notebook so the charts are saved inside it =="
jupyter nbconvert --to notebook --execute --inplace phase2_eda/03_eda.ipynb 2>&1 | tee logs/06_eda_notebook.txt

echo "Done. Check the logs/ folder."
