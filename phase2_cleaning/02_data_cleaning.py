#!/usr/bin/env python
# coding: utf-8

# # Phase 2: Data Cleaning & Preprocessing (PySpark)
# Input: 13% random sample (seed 42) of US Accidents, stored in HDFS. Output: cleaned Parquet in `cleaned/`.

# In[1]:


import os
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import SparkSession, functions as F

BASE = os.environ.get("BASE", "hdfs://localhost:9000/user/medo/us_accidents")
spark = (SparkSession.builder.appName("US_Accidents_Cleaning")
         .config("spark.driver.memory", "4g")
         .config("spark.sql.shuffle.partitions", "16")
         .config("spark.sql.ansi.enabled", "false")
         .getOrCreate())


# ## 1. Load and profile

# In[2]:


raw = spark.read.csv(f"{BASE}/raw/us_accidents_sample.csv", header=True, inferSchema=True, quote='"', escape='"')
raw = raw.toDF(*[c.replace("(%)", "_pct").replace("(", "_").replace(")", "") for c in raw.columns]).cache()
rows_raw = raw.count()
print("Rows:", rows_raw, "Columns:", len(raw.columns))
raw.printSchema()


# In[3]:


def missing_pct(df):
    n = df.count()
    r = df.select([F.round(100 * F.sum(F.col(c).isNull().cast("int")) / n, 2).alias(c) for c in df.columns]).first()
    return pd.Series(r.asDict()).sort_values(ascending=False)

before = missing_pct(raw)
print(before[before > 0])
before[before > 0].sort_values().plot.barh(figsize=(8, 7), title="Missing values before cleaning (%)")
plt.tight_layout(); plt.show()


# ## 2. Remove duplicates
# Exact duplicate IDs first, then the same accident reported twice (same times and coordinates).

# In[4]:


log = [("Raw data", rows_raw)]
df = raw.dropDuplicates(["ID"]).dropDuplicates(["Start_Time", "End_Time", "Start_Lat", "Start_Lng"])
log.append(("After removing duplicates", df.count()))
print(log[-1])


# ## 3. Drop columns
# `End_Lat`, `End_Lng`, `Wind_Chill_F`: many missing values or redundant with other columns. `Country`, `Turning_Loop`: (near) constant.
# The rest are free text or redundant and are not needed for the analysis.

# In[5]:


df = df.drop("End_Lat", "End_Lng", "Wind_Chill_F", "Country", "Turning_Loop", "Description", "Weather_Timestamp",
             "Airport_Code", "Civil_Twilight", "Nautical_Twilight", "Astronomical_Twilight")


# ## 4. Fix types and remove invalid records

# In[6]:


for c in ["Start_Time", "End_Time"]:
    df = df.withColumn(c, F.to_timestamp(F.substring(F.col(c).cast("string"), 1, 19), "yyyy-MM-dd HH:mm:ss"))
df = df.withColumn("Duration_min", (F.col("End_Time").cast("long") - F.col("Start_Time").cast("long")) / 60)
df = df.dropna(subset=["Severity", "Start_Time", "End_Time", "Start_Lat", "Start_Lng", "State"])
df = df.filter(F.col("Severity").between(1, 4)
               & F.col("Start_Lat").between(24, 50) & F.col("Start_Lng").between(-125, -66))
log.append(("After removing invalid records", df.count()))


# ## 5. Outliers
# Accidents with zero/negative duration or longer than 24 hours are removed. Impossible weather readings become null
# (the row is kept). Distance is capped at its 99th percentile.

# In[7]:


df = df.filter((F.col("Duration_min") > 0) & (F.col("Duration_min") <= 1440))
log.append(("After duration outliers", df.count()))

limits = {"Temperature_F": (-60, 130), "Humidity_pct": (0, 100), "Pressure_in": (20, 32),
          "Visibility_mi": (0, 50), "Wind_Speed_mph": (0, 150), "Precipitation_in": (0, 10)}
for c, (lo, hi) in limits.items():
    df = df.withColumn(c, F.when(F.col(c).between(lo, hi), F.col(c).cast("double")))

p99 = df.approxQuantile("Distance_mi", [0.99], 0.001)[0]
df = df.withColumn("Distance_mi", F.least(F.col("Distance_mi"), F.lit(p99)))
print("Distance cap (miles):", p99)


# ## 6. Missing values
# Weather numbers: median of the same state and month (join), then the overall median.
# Precipitation: assumed 0, with a flag column. Categories: "Unknown".

# In[8]:


df = df.withColumn("Month", F.month("Start_Time"))
df = (df.withColumn("Precipitation_Missing", F.col("Precipitation_in").isNull().cast("int"))
        .fillna({"Precipitation_in": 0.0}))

num = ["Temperature_F", "Humidity_pct", "Pressure_in", "Visibility_mi", "Wind_Speed_mph"]
overall = df.select([F.percentile_approx(c, 0.5).alias(c) for c in num]).first().asDict()
medians = df.groupBy("State", "Month").agg(*[F.percentile_approx(c, 0.5).alias(c + "_med") for c in num])
df = df.join(F.broadcast(medians), ["State", "Month"], "left")
for c in num:
    df = df.withColumn(c, F.coalesce(F.col(c), F.col(c + "_med"), F.lit(overall[c]))).drop(c + "_med")

df = df.fillna("Unknown", subset=["Weather_Condition", "Wind_Direction", "Sunrise_Sunset",
                                  "City", "Street", "Zipcode", "Timezone"])


# ## 7. Fix inconsistencies
# The same wind direction is written in different ways (e.g. `S` and `South`).

# In[9]:


wd = F.upper(F.trim("Wind_Direction"))
df = df.withColumn("Wind_Direction",
    F.when(wd == "NORTH", "N").when(wd == "SOUTH", "S").when(wd == "EAST", "E").when(wd == "WEST", "W")
     .when(wd.isin("VAR", "VARIABLE"), "VAR").when(wd == "CALM", "CALM").when(wd == "UNKNOWN", "Unknown").otherwise(wd))


# ## 8. Feature engineering

# In[10]:


w = F.lower("Weather_Condition")
road = ["Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit", "Railway", "Roundabout",
        "Station", "Stop", "Traffic_Calming", "Traffic_Signal"]
df = (df.withColumn("Year", F.year("Start_Time"))
        .withColumn("Hour", F.hour("Start_Time"))
        .withColumn("Day_of_Week", F.dayofweek("Start_Time"))
        .withColumn("Is_Weekend", F.col("Day_of_Week").isin(1, 7).cast("int"))
        .withColumn("Is_Rush_Hour", ((F.col("Is_Weekend") == 0) &
                    (F.col("Hour").between(7, 9) | F.col("Hour").between(16, 18))).cast("int"))
        .withColumn("Season", F.when(F.col("Month").isin(12, 1, 2), "Winter")
                    .when(F.col("Month").isin(3, 4, 5), "Spring")
                    .when(F.col("Month").isin(6, 7, 8), "Summer").otherwise("Fall"))
        .withColumn("Weather_Group",
                    F.when(w == "unknown", "Unknown")
                    .when(w.rlike("thunder|t-storm|tornado|squall"), "Storm")
                    .when(w.rlike("snow|sleet|ice|wintry|hail|freezing"), "Snow/Ice")
                    .when(w.rlike("rain|drizzle|shower"), "Rain")
                    .when(w.rlike("fog|mist|haze|smoke|dust|sand|ash"), "Low Visibility")
                    .when(w.rlike("cloud|overcast"), "Cloudy")
                    .when(w.rlike("fair|clear"), "Clear").otherwise("Other"))
        .withColumn("Road_Feature_Count", sum(F.col(c).cast("int") for c in road)))


# ## 9. Validate and summarize

# In[11]:


df = df.cache()
log.append(("Final clean data", df.count()))
summary = pd.DataFrame(log, columns=["Step", "Rows"])
print(summary.to_string(index=False))
after = missing_pct(df)
print("\nColumns still containing nulls:\n", after[after > 0])
print("Columns:", len(df.columns))
df.select("Duration_min", "Distance_mi", *num).summary().show()
df.groupBy("Severity").count().orderBy("Severity").show()


# ## 10. Save to HDFS

# In[12]:


out = f"{BASE}/cleaned/accidents_clean"
df.write.mode("overwrite").parquet(out)
print("Saved rows:", spark.read.parquet(out).count())


# In[13]:


spark.stop()
