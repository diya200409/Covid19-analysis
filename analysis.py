# ============================================================
# COVID-19 Vaccination Analysis — India
# Standalone Analysis Script (Without Streamlit)
# Saves all charts as PNG files
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================
print("=" * 60)
print(" COVID-19 Vaccination Analysis — India")
print("=" * 60)

try:
    df = pd.read_csv("covid_vaccine_statewise.csv")
    print(f"\n✅ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    using_demo = False
except FileNotFoundError:
    print("\n⚠️  CSV not found. Generating demo data for analysis...")
    using_demo = True

# ============================================================
# STEP 2: DEMO DATA (if CSV not found)
# ============================================================
if using_demo:
    np.random.seed(42)
    states = [
        "Maharashtra", "Uttar Pradesh", "Karnataka", "Tamil Nadu",
        "Rajasthan", "Gujarat", "West Bengal", "Andhra Pradesh",
        "Madhya Pradesh", "Kerala", "Bihar", "Telangana",
        "Odisha", "Haryana", "Punjab", "Assam",
        "Chhattisgarh", "Jharkhand", "Delhi", "Goa"
    ]
    base = [112, 199, 61, 72, 68, 60, 91, 49, 72, 33, 104, 35, 42, 25, 28, 31, 25, 33, 2, 1.5]
    first  = [int(p * 1e6 * np.random.uniform(0.80, 0.99)) for p in base]
    second = [int(f * np.random.uniform(0.55, 0.80)) for f in first]
    male   = [int(f * np.random.uniform(0.48, 0.54)) for f in first]
    female = [f - m for f, m in zip(first, male)]
    state_df = pd.DataFrame({
        'State': states,
        'First Dose Administered': first,
        'Second Dose Administered': second,
        'Male (Individuals Vaccinated)': male,
        'Female (Individuals Vaccinated)': female,
        'Total Doses Administered': [f + s for f, s in zip(first, second)]
    })
    FIRST  = 'First Dose Administered'
    SECOND = 'Second Dose Administered'
    MALE   = 'Male (Individuals Vaccinated)'
    FEMALE = 'Female (Individuals Vaccinated)'
    TOTAL  = 'Total Doses Administered'
else:
    # ============================================================
    # STEP 3: DATA PROCESSING (Real Dataset)
    # ============================================================

    # Strip column names
    df.columns = df.columns.str.strip()

    print("\n📋 Column Names:")
    for c in df.columns:
        print(f"   → {c}")

    # Convert date
    df['Updated On'] = pd.to_datetime(df['Updated On'], dayfirst=True, errors='coerce')
    df.dropna(subset=['Updated On'], inplace=True)

    # Fill missing numeric values with 0 (done after groupby to preserve last valid values)
    # numeric_cols = df.select_dtypes(include=[np.number]).columns
    # df[numeric_cols] = df[numeric_cols].fillna(0)

    print(f"\n📅 Date range: {df['Updated On'].min().date()} → {df['Updated On'].max().date()}")
    print(f"🗺️  States found: {df['State'].nunique()}")

    # Detect columns
    def find_col(df, keywords):
        for col in df.columns:
            if all(k.lower() in col.lower() for k in keywords):
                return col
        return None

    FIRST  = find_col(df, ['first', 'dose']) or 'First Dose Administered'
    SECOND = find_col(df, ['second', 'dose']) or 'Second Dose Administered'
    # Prefer 'Individuals Vaccinated' columns; fall back to 'Doses Administered'
    MALE   = (find_col(df, ['male', 'individuals']) or
              find_col(df, ['male', 'doses']) or
              find_col(df, ['male']) or 'Male (Doses Administered)')
    FEMALE = (find_col(df, ['female', 'individuals']) or
              find_col(df, ['female', 'doses']) or
              find_col(df, ['female']) or 'Female (Doses Administered)')
    TOTAL  = find_col(df, ['total', 'dose']) or 'Total Doses Administered'

    print(f"\n🔑 Mapped Columns:")
    print(f"   First Dose  → {FIRST}")
    print(f"   Second Dose → {SECOND}")
    print(f"   Male        → {MALE}")
    print(f"   Female      → {FEMALE}")
    print(f"   Total       → {TOTAL}")

    # Remove aggregate India row; get latest non-null state-wise record
    key_cols = [FIRST, SECOND]
    state_df = (
        df[df['State'] != 'India']
        .sort_values('Updated On')
        .dropna(subset=key_cols, how='all')
        .groupby('State', as_index=False)
        .last()
    )
    # Fill any remaining NaN in numeric cols with 0
    numeric_cols2 = state_df.select_dtypes(include=[np.number]).columns
    state_df[numeric_cols2] = state_df[numeric_cols2].fillna(0)

print(f"\n✅ State-wise records: {len(state_df)}")


# ============================================================
# STEP 4: ANALYSIS — STATE-WISE TOTALS
# ============================================================

print("\n" + "=" * 60)
print(" ANALYSIS RESULTS")
print("=" * 60)

# (a) First Dose — state-wise
print("\n(a) FIRST DOSE — State-wise Vaccinated Persons")
first_dose_series = state_df.set_index('State')[FIRST].sort_values(ascending=False)
for state, val in first_dose_series.items():
    print(f"   {state:<30} {int(val):>15,}")

# (b) Second Dose — state-wise
print("\n(b) SECOND DOSE — State-wise Vaccinated Persons")
second_dose_series = state_df.set_index('State')[SECOND].sort_values(ascending=False)
for state, val in second_dose_series.items():
    print(f"   {state:<30} {int(val):>15,}")

# (c) Male vaccinated
total_male = int(state_df[MALE].sum())
print(f"\n(c) TOTAL MALES VACCINATED   : {total_male:,}")

# (d) Female vaccinated
total_female = int(state_df[FEMALE].sum())
print(f"(d) TOTAL FEMALES VACCINATED : {total_female:,}")

total_doses = int(state_df[TOTAL].sum())
print(f"\n✅ GRAND TOTAL DOSES         : {total_doses:,}")


# ============================================================
# STEP 5: VISUALIZATION
# ============================================================

# Dark theme
plt.rcParams.update({
    'figure.facecolor': '#0a0f1e',
    'axes.facecolor':   '#0d1b2a',
    'axes.edgecolor':   '#1e3a5f',
    'text.color':       '#cde8ff',
    'axes.labelcolor':  '#8ab4f8',
    'xtick.color':      '#8ab4f8',
    'ytick.color':      '#8ab4f8',
    'grid.color':       '#1a2d4a',
    'grid.alpha':       0.6,
    'axes.titlecolor':  '#e8f4ff',
    'axes.titlesize':   13,
    'axes.titlepad':    14,
    'font.family':      'DejaVu Sans',
})

os.makedirs("charts", exist_ok=True)


# ── CHART 1: Top 10 States — First Dose ──────────────────────
top10_f = state_df.nlargest(10, FIRST).sort_values(FIRST)
fig, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.Blues(np.linspace(0.4, 0.9, 10))
bars = ax.barh(top10_f['State'], top10_f[FIRST], color=colors, edgecolor='#00d2ff', linewidth=0.5)
ax.set_title("Top 10 States — First Dose Vaccinated", fontsize=14, fontweight='bold')
ax.set_xlabel("Persons Vaccinated")
ax.grid(axis='x', alpha=0.3)
for bar in bars:
    val = bar.get_width()
    ax.text(val * 1.01, bar.get_y() + bar.get_height() / 2,
            f'{val/1e6:.1f}M', va='center', fontsize=8, color='#8ab4f8')
plt.tight_layout()
plt.savefig("charts/chart1_first_dose_top10.png", dpi=150, bbox_inches='tight')
print("\n📊 Saved: charts/chart1_first_dose_top10.png")
plt.close()


# ── CHART 2: Top 10 States — Second Dose ─────────────────────
top10_s = state_df.nlargest(10, SECOND).sort_values(SECOND)
fig, ax = plt.subplots(figsize=(10, 6))
colors2 = plt.cm.GnBu(np.linspace(0.4, 0.9, 10))
bars2 = ax.barh(top10_s['State'], top10_s[SECOND], color=colors2, edgecolor='#3a7bd5', linewidth=0.5)
ax.set_title("Top 10 States — Second Dose Vaccinated", fontsize=14, fontweight='bold')
ax.set_xlabel("Persons Vaccinated")
ax.grid(axis='x', alpha=0.3)
for bar in bars2:
    val = bar.get_width()
    ax.text(val * 1.01, bar.get_y() + bar.get_height() / 2,
            f'{val/1e6:.1f}M', va='center', fontsize=8, color='#8ab4f8')
plt.tight_layout()
plt.savefig("charts/chart2_second_dose_top10.png", dpi=150, bbox_inches='tight')
print("📊 Saved: charts/chart2_second_dose_top10.png")
plt.close()


# ── CHART 3: Male vs Female — Pie Chart ──────────────────────
fig, ax = plt.subplots(figsize=(7, 7))
labels = ['Male', 'Female']
sizes  = [total_male, total_female]
colors3 = ['#00d2ff', '#f72585']
explode = (0.05, 0.05)
if sum(sizes) > 0:
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors3, explode=explode,
        autopct='%1.1f%%', startangle=140,
        wedgeprops=dict(edgecolor='#0a0f1e', linewidth=2),
        textprops=dict(color='#cde8ff', fontsize=12)
    )
    for at in autotexts:
        at.set_fontsize(13)
        at.set_fontweight('bold')
        at.set_color('#ffffff')
else:
    ax.text(0.5, 0.5, 'No gender data available', ha='center', va='center',
            fontsize=13, color='#cde8ff', transform=ax.transAxes)
ax.set_title("Male vs Female — Vaccination Distribution", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("charts/chart3_gender_pie.png", dpi=150, bbox_inches='tight')
print("📊 Saved: charts/chart3_gender_pie.png")
plt.close()


# ── CHART 4: Vaccination Trend (Line) ────────────────────────
if not using_demo:
    india_trend = df[df['State'] == 'India'].sort_values('Updated On')
else:
    dates = pd.date_range("2021-01-16", periods=120, freq="W")
    cumf  = np.cumsum(np.random.randint(3_000_000, 20_000_000, size=120))
    cums  = (cumf * 0.45).astype(int)
    cumt  = cumf + cums
    india_trend = pd.DataFrame({'Updated On': dates, FIRST: cumf, SECOND: cums, TOTAL: cumt})

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(india_trend['Updated On'], india_trend[FIRST],  color='#00d2ff', lw=2, label='First Dose')
ax.plot(india_trend['Updated On'], india_trend[SECOND], color='#3a7bd5', lw=2, label='Second Dose')
if TOTAL in india_trend.columns:
    ax.plot(india_trend['Updated On'], india_trend[TOTAL], color='#f72585', lw=1.5, ls='--', label='Total Doses')
ax.fill_between(india_trend['Updated On'], india_trend[FIRST],  alpha=0.08, color='#00d2ff')
ax.fill_between(india_trend['Updated On'], india_trend[SECOND], alpha=0.08, color='#3a7bd5')
ax.set_title("India — Vaccination Trend Over Time", fontsize=14, fontweight='bold')
ax.set_xlabel("Date")
ax.set_ylabel("Cumulative Doses")
ax.legend(facecolor='#0d1b2a', edgecolor='#1e3a5f', labelcolor='#cde8ff')
ax.grid(alpha=0.2)
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig("charts/chart4_trend_line.png", dpi=150, bbox_inches='tight')
print("📊 Saved: charts/chart4_trend_line.png")
plt.close()


print("\n✅ All charts saved in 'charts/' folder.")
print("   Run 'streamlit run app.py' for the interactive dashboard.\n")
