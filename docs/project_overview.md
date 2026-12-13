# US Traffic Accident Analysis and Severity Prediction

## 1. Problem Definition
Road traffic accidents are a major safety concern across the United States, causing injuries, congestion, road closures, and economic losses. This project uses Big Data technologies (Hadoop HDFS, Hadoop MapReduce, Apache Spark / PySpark, and PySpark MLlib) to analyze large-scale US traffic accident records and predict accident severity based on time, location, weather, and road infrastructure features.

## 2. Analytical Questions
1. Which US states and cities have the highest numbers of reported traffic accidents?
2. During which hours, days of the week, and months do traffic accidents occur most frequently?
3. How do weather conditions (rain, snow, fog, storm, visibility, temperature) relate to accident severity?
4. Which road infrastructure features (traffic signals, junctions, crossings, stops, etc.) are associated with accident counts and severity?
5. Which factors contribute most to predicting the severity of traffic accidents?
6. How accurately can Machine Learning models predict accident severity using historical accident data?
7. Do accident counts and severity differ between daytime and nighttime?
8. How has the number of reported accidents changed over the years (2016–2023)?

## 3. Dataset Information
| Item | Details |
| :--- | :--- |
| **Dataset Name** | US Accidents (2016–2023) |
| **Kaggle URL** | https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents |
| **Author's Page** | https://smoosavi.org/datasets/us_accidents |
| **Authors** | Sobhan Moosavi, Mohammad Hossein Samavatian, Srinivasan Parthasarathy, Rajiv Ramnath (The Ohio State University) |
| **Original File** | `US_Accidents_March23.csv` (~3 GB, 7,728,394 rows, 46 columns) |
| **Working Sample** | `us_accidents_sample.csv` — 13% random sample (`df.sample(frac=0.13, random_state=42)`), 1,004,691 rows, ~378 MiB |
| **Time Span** | February 2016 – March 2023 |
| **Coverage** | 49 contiguous U.S. states |
| **License** | CC BY-NC-SA 4.0 |

### Why a 13% Sample?
The full 3 GB CSV (7.7M rows) is too heavy for single-node personal laptops running WSL2 + Hadoop + Spark locally. A reproducible 13% random sample (`random_state=42`) gives ~1 million records (~378 MiB), which comfortably exceeds the 500,000-record / 200 MB requirement while remaining runnable on team laptops. Rare classes (Severity 1 and 4) may have slightly higher variance compared to the full dataset.

### Dataset Profile (46 Columns)
| Group | Columns | Type |
| :--- | :--- | :--- |
| **Identification** | `ID`, `Source` | String |
| **Severity (Target)** | `Severity` (1 = least impact, 4 = greatest impact) | Integer |
| **Time** | `Start_Time`, `End_Time`, `Weather_Timestamp` | Timestamp |
| **Location** | `Start_Lat`, `Start_Lng`, `End_Lat`, `End_Lng`, `Street`, `City`, `County`, `State`, `Zipcode`, `Country`, `Timezone`, `Airport_Code` | Double / String |
| **Distance & Text** | `Distance(mi)`, `Description` | Double / Text |
| **Weather** | `Temperature(F)`, `Wind_Chill(F)`, `Humidity(%)`, `Pressure(in)`, `Visibility(mi)`, `Wind_Direction`, `Wind_Speed(mph)`, `Precipitation(in)`, `Weather_Condition` | Double / String |
| **Road Features** | `Amenity`, `Bump`, `Crossing`, `Give_Way`, `Junction`, `No_Exit`, `Railway`, `Roundabout`, `Station`, `Stop`, `Traffic_Calming`, `Traffic_Signal`, `Turning_Loop` | Boolean |
| **Daylight** | `Sunrise_Sunset`, `Civil_Twilight`, `Nautical_Twilight`, `Astronomical_Twilight` | String (Day/Night) |

## 4. Five Vs of Big Data
- **Volume**: ~7.7M rows × 46 columns (~3 GB raw CSV; ~1M rows in our HDFS sample), exposing single-machine Pandas memory and speed limits.
- **Velocity**: Records are aggregated from near-real-time traffic APIs (MapQuest, Bing) and periodically refreshed.
- **Variety**: Numeric weather measurements, boolean road indicators, timestamps, GPS coordinates, categorical weather/wind fields, and unstructured text descriptions.
- **Veracity**: Multi-source aggregation leads to missing weather readings (up to 44% on `End_Lat`/`End_Lng`, 28.6% on `Precipitation`), duplicates, inconsistent wind directions, and implausible durations.
- **Value**: Actionable insights for traffic management, infrastructure planning, weather-based alerts, and severity prediction.

## 5. References
- Moosavi et al., *"A Countrywide Traffic Accident Dataset"*, 2019 (https://arxiv.org/abs/1906.05409)
- Moosavi et al., *"Accident Risk Prediction based on Heterogeneous Sparse Data: New Dataset and Insights"*, ACM SIGSPATIAL 2019 (https://arxiv.org/abs/1909.09638)
