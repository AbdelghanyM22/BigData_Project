# HDFS Setup and Shared Dataset Guide

This guide documents the reproducible single-node Hadoop HDFS setup used across the team (WSL2 Ubuntu 22.04, Java 11, Hadoop 3.3.6).

## 1. Sample Dataset
Because the full `US_Accidents_March23.csv` (~3 GB, 7.7M rows) is too large for personal machines, we use a reproducible 13% random sample generated on Kaggle with:

```python
df.sample(frac=0.13, random_state=42)
```

- **File**: `us_accidents_sample.csv` (~377.8 MiB, 1,004,691 rows, 46 columns)
- **Download link**: https://drive.google.com/file/d/1483USjMEm7IPZnc20wF0AUZo-dUmcoFp/view?usp=sharing

## 2. HDFS Directory Structure
```text
/user/medo/us_accidents/
├── raw/
│   └── us_accidents_sample.csv     # 377.8 MiB, 3 blocks (128 MiB default block size), replication=1
├── cleaned/
│   └── accidents_clean/            # Phase 2 output (Parquet, 996,288 rows, 46 columns)
└── results/                        # EDA outputs, MapReduce/Spark benchmarks, MLlib outputs
```

## 3. Environment Setup (WSL2 Ubuntu 22.04)

```bash
# 1. Install Java 11 and SSH
sudo apt update && sudo apt install -y openjdk-11-jdk ssh wget python3-pip

# 2. Download Hadoop 3.3.6
cd ~
wget https://archive.apache.org/dist/hadoop/common/hadoop-3.3.6/hadoop-3.3.6.tar.gz
tar -xzf hadoop-3.3.6.tar.gz
mv hadoop-3.3.6 hadoop

# 3. Environment variables
cat >> ~/.bashrc << 'EOF'
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
export HADOOP_HOME=$HOME/hadoop
export PATH=$PATH:$HADOOP_HOME/bin:$HADOOP_HOME/sbin
EOF
source ~/.bashrc
echo "export JAVA_HOME=$JAVA_HOME" >> ~/hadoop/etc/hadoop/hadoop-env.sh
```

Configure `~/hadoop/etc/hadoop/core-site.xml`:
```xml
<configuration>
  <property>
    <name>fs.defaultFS</name>
    <value>hdfs://localhost:9000</value>
  </property>
  <property>
    <name>hadoop.tmp.dir</name>
    <value>/home/YOUR_UBUNTU_USERNAME/hadoopdata</value>
  </property>
</configuration>
```

Configure `~/hadoop/etc/hadoop/hdfs-site.xml`:
```xml
<configuration>
  <property>
    <name>dfs.replication</name>
    <value>1</value>
  </property>
</configuration>
```

Set up passwordless SSH and format NameNode (format once only):
```bash
mkdir -p ~/hadoopdata
ssh-keygen -t rsa -P "" -f ~/.ssh/id_rsa
cat ~/.ssh/id_rsa.pub >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
sudo service ssh start

hdfs namenode -format
start-dfs.sh
jps   # should show NameNode, DataNode, SecondaryNameNode
```

## 4. Upload and Verify Data in HDFS
```bash
hdfs dfs -mkdir -p /user/medo/us_accidents/raw
hdfs dfs -mkdir -p /user/medo/us_accidents/cleaned
hdfs dfs -mkdir -p /user/medo/us_accidents/results

hdfs dfs -put /path/to/us_accidents_sample.csv /user/medo/us_accidents/raw/
hdfs dfs -ls -h /user/medo/us_accidents/raw
hdfs fsck /user/medo/us_accidents/raw/us_accidents_sample.csv -files -blocks
```

All notebooks read `BASE = os.environ.get("BASE", "hdfs://localhost:9000/user/medo/us_accidents")`, so you can also override `BASE` to a local folder path if running Spark locally without HDFS.
