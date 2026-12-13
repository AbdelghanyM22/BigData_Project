#!/usr/bin/env bash
# Run Hadoop Streaming MapReduce job on HDFS for State Accident Count & Avg Severity
# Usage: bash phase3_processing/run_hadoop_streaming.sh [hdfs_input_csv] [hdfs_output_dir]

set -euo pipefail

INPUT_PATH="${1:-/user/medo/us_accidents/results/mr_input_100}"
OUTPUT_PATH="${2:-/user/medo/us_accidents/results/mr_output_state_severity}"
STREAMING_JAR=$(find "${HADOOP_HOME:-$HOME/hadoop}/share/hadoop/tools/lib" -name "hadoop-streaming-*.jar" | head -n 1)

if [ -z "$STREAMING_JAR" ]; then
  echo "Error: hadoop-streaming jar not found under HADOOP_HOME=${HADOOP_HOME:-$HOME/hadoop}"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

hdfs dfs -rm -r -f "$OUTPUT_PATH" || true

START_TIME=$(date +%s.%N)

hadoop jar "$STREAMING_JAR" \
  -D mapreduce.job.name="US_Accidents_State_Severity" \
  -files "$SCRIPT_DIR/mapper.py,$SCRIPT_DIR/combiner.py,$SCRIPT_DIR/reducer.py" \
  -mapper "python3 mapper.py" \
  -combiner "python3 combiner.py" \
  -reducer "python3 reducer.py" \
  -input "$INPUT_PATH" \
  -output "$OUTPUT_PATH"

END_TIME=$(date +%s.%N)
ELAPSED=$(python3 -c "print(f'{float($END_TIME) - float($START_TIME):.2f}')")
echo "Hadoop Streaming finished in ${ELAPSED}s"

echo "--- Top 10 States (sorted by accident count) ---"
hdfs dfs -cat "$OUTPUT_PATH/part-*" | sort -t$'\t' -k2 -nr | head -n 10
