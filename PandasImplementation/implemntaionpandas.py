# %%
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

WORK_DIR = Path("outputs/phase3_bench")
WORK_DIR.mkdir(parents=True, exist_ok=True)
FRACTIONS = [0.10, 0.25, 0.50, 1.00]

# %%
base = pd.read_parquet("accidents_clean", columns=["State", "Severity"])
print("Base rows:", f"{len(base):,}")   
for frac in FRACTIONS:
    tag = int(frac * 100)
    sub = base if frac == 1.0 else base.sample(frac=frac, random_state=42)
    sub.to_csv(WORK_DIR / f"state_severity_{tag}.csv", index=False)
    print(f"{tag}% -> {len(sub):,} rows")

# %%
def run_pandas(csv_path: Path):
    t0 = time.perf_counter()
    pdf = pd.read_csv(csv_path)
    res = (pdf.groupby("State", as_index=False)
           .agg(accident_count=("Severity", "count"), avg_severity=("Severity", "mean"))
           .sort_values("State").reset_index(drop=True))
    return res, time.perf_counter() - t0

# %%
REPEATS = 3

results = []
for frac in FRACTIONS:
    tag = int(frac * 100)
    csv_path = WORK_DIR / f"state_severity_{tag}.csv"

    times = []
    for _ in range(REPEATS):
        res, t = run_pandas(csv_path)
        times.append(t)

    res.to_csv(WORK_DIR / f"pandas_result_{tag}.csv", index=False)

    n_rows = int(res["accident_count"].sum())
    results.append({
        "Fraction_pct": tag,
        "Rows": n_rows,
        "Pandas_s": round(sum(times) / len(times), 3),   
        "Pandas_first_s": round(times[0], 3)  
       
    })
    print(f"[{tag:3d}% | {n_rows:7,d} rows] mean={sum(times)/len(times):.3f}s "
          f"(runs: {', '.join(f'{x:.3f}' for x in times)})")

pandas_df = pd.DataFrame(results)
pandas_df.to_csv(WORK_DIR / "pandas_timings.csv", index=False)
pandas_df

# %%
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(pandas_df["Rows"] / 1e3, pandas_df["Pandas_s"], marker="o", label="Pandas")
ax.set_title("Pandas Execution Time vs Input Size")
ax.set_xlabel("Input Size (thousands of rows)")
ax.set_ylabel("Execution Time (seconds)")
ax.legend()
ax.grid(alpha=0.3)
ax.set_ylim(bottom=0)
plt.tight_layout()
plt.savefig(WORK_DIR / "pandas_timings.png", dpi=150)
plt.show()
