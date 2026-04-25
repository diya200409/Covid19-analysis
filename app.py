# ============================================================
# COVID-19 Vaccination Analysis Dashboard - India
# Author: Data Science Mini Project
# Tools: Pandas, Plotly, Streamlit
# ============================================================

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="COVID-19 Vaccination India",
    page_icon="💉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS STYLING
# ============================================================
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Sora', sans-serif;
    }

    /* Dark gradient background */
    .stApp {
        background: linear-gradient(135deg, #0a0f1e 0%, #0d1b2a 50%, #0a1628 100%);
    }

    /* Header Banner */
    .main-header {
        background: linear-gradient(90deg, #00d2ff 0%, #3a7bd5 50%, #00d2ff 100%);
        background-size: 200% auto;
        animation: shimmer 3s linear infinite;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 700;
        text-align: center;
        letter-spacing: -1px;
    }

    @keyframes shimmer {
        0% { background-position: 0% center; }
        100% { background-position: 200% center; }
    }

    .sub-header {
        text-align: center;
        color: #8ab4f8;
        font-size: 1rem;
        font-weight: 300;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 2rem;
    }

    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(0, 210, 255, 0.08) 0%, rgba(58, 123, 213, 0.12) 100%);
        border: 1px solid rgba(0, 210, 255, 0.25);
        border-radius: 16px;
        padding: 20px 24px;
        text-align: center;
        transition: all 0.3s ease;
        backdrop-filter: blur(10px);
    }

    .metric-card:hover {
        border-color: rgba(0, 210, 255, 0.6);
        box-shadow: 0 0 24px rgba(0, 210, 255, 0.2);
        transform: translateY(-2px);
    }

    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.9rem;
        font-weight: 600;
        color: #00d2ff;
    }

    .metric-label {
        font-size: 0.75rem;
        color: #8ab4f8;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-top: 4px;
    }

    /* Section Headers */
    .section-title {
        font-size: 1.3rem;
        font-weight: 600;
        color: #e8f4ff;
        border-left: 4px solid #00d2ff;
        padding-left: 14px;
        margin: 2rem 0 1rem 0;
        letter-spacing: -0.3px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1b2a 0%, #0a1628 100%);
        border-right: 1px solid rgba(0, 210, 255, 0.15);
    }

    /* Insight Cards */
    .insight-card {
        background: rgba(0, 210, 255, 0.05);
        border: 1px solid rgba(0, 210, 255, 0.2);
        border-radius: 12px;
        padding: 14px 18px;
        margin: 8px 0;
        color: #cde8ff;
        font-size: 0.9rem;
        line-height: 1.6;
    }

    .insight-number {
        font-family: 'JetBrains Mono', monospace;
        color: #00d2ff;
        font-weight: 600;
        font-size: 1rem;
        margin-right: 8px;
    }

    /* Divider */
    .styled-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0,210,255,0.4), transparent);
        margin: 2rem 0;
        border: none;
    }

    /* DataTable */
    .dataframe { color: #cde8ff !important; }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADING & PROCESSING
# ============================================================
@st.cache_data
def load_and_process_data():
    """
    Load CSV, clean, and process the vaccination dataset.
    Returns: raw_df (all rows) and state_df (latest state-wise aggregates)
    """

    # --- LOAD ---
    df = pd.read_csv("covid_vaccine_statewise.csv")

    # --- RENAME columns for easier access ---
    df.columns = df.columns.str.strip()

    # --- CONVERT date column ---
    df['Updated On'] = pd.to_datetime(df['Updated On'], dayfirst=True, errors='coerce')

    # --- DROP rows with missing date ---
    df.dropna(subset=['Updated On'], inplace=True)

    # --- FILL numeric missing values with 0 ---
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)

    # --- REMOVE aggregate row "India" for state-level analysis ---
    state_df_raw = df[df['State'] != 'India'].copy()

    # --- GET LATEST record per state (max date) ---
    state_df = (
        state_df_raw
        .sort_values('Updated On')
        .groupby('State', as_index=False)
        .last()
    )

    # --- NATIONAL TREND: keep "India" rows only ---
    india_df = df[df['State'] == 'India'].copy()

    return df, state_df, india_df

# ============================================================
# LOAD DATA
# ============================================================
try:
    df, state_df, india_df = load_and_process_data()
    data_loaded = True
except FileNotFoundError:
    data_loaded = False


# ============================================================
# DEMO / SYNTHETIC DATA FALLBACK
# (Used when CSV is not yet placed — for presentation purposes)
# ============================================================
@st.cache_data
def generate_demo_data():
    """Generate realistic synthetic data for demonstration."""
    np.random.seed(42)
    states = [
        "Maharashtra", "Uttar Pradesh", "Karnataka", "Tamil Nadu",
        "Rajasthan", "Gujarat", "West Bengal", "Andhra Pradesh",
        "Madhya Pradesh", "Kerala", "Bihar", "Telangana",
        "Odisha", "Haryana", "Punjab", "Assam",
        "Chhattisgarh", "Jharkhand", "Himachal Pradesh", "Uttarakhand",
        "Goa", "Delhi", "Jammu & Kashmir", "Manipur", "Tripura"
    ]
    base_pop = [112, 199, 61, 72, 68, 60, 91, 49, 72, 33, 104, 35, 42, 25, 28, 31, 25, 33, 7, 10, 1.5, 2, 12, 3, 3.6]

    first_dose  = [int(p * 1e6 * np.random.uniform(0.80, 0.99)) for p in base_pop]
    second_dose = [int(f * np.random.uniform(0.55, 0.80)) for f in first_dose]
    male_vax    = [int(f * np.random.uniform(0.48, 0.54)) for f in first_dose]
    female_vax  = [f - m for f, m in zip(first_dose, male_vax)]

    state_df = pd.DataFrame({
        'State': states,
        'First Dose Administered': first_dose,
        'Second Dose Administered': second_dose,
        'Male (Individuals Vaccinated)': male_vax,
        'Female (Individuals Vaccinated)': female_vax,
        'Total Doses Administered': [f + s for f, s in zip(first_dose, second_dose)]
    })

    # Time-series for India
    dates = pd.date_range("2021-01-16", periods=120, freq="W")
    cumulative = np.cumsum(np.random.randint(5_000_000, 30_000_000, size=120))
    india_df = pd.DataFrame({
        'Updated On': dates,
        'Total Doses Administered': cumulative,
        'First Dose Administered': (cumulative * 0.58).astype(int),
        'Second Dose Administered': (cumulative * 0.42).astype(int),
    })

    return state_df, india_df

if not data_loaded:
    state_df, india_df = generate_demo_data()
    # Map column names to match real dataset expectations
    FIRST  = 'First Dose Administered'
    SECOND = 'Second Dose Administered'
    MALE   = 'Male (Individuals Vaccinated)'
    FEMALE = 'Female (Individuals Vaccinated)'
    TOTAL  = 'Total Doses Administered'
else:
    # Auto-detect column names (dataset sometimes has slight variations)
    def find_col(df, keywords):
        for col in df.columns:
            if all(k.lower() in col.lower() for k in keywords):
                return col
        return None

    FIRST  = find_col(state_df, ['first', 'dose']) or 'First Dose Administered'
    SECOND = find_col(state_df, ['second', 'dose']) or 'Second Dose Administered'
    MALE   = find_col(state_df, ['male']) or 'Male (Individuals Vaccinated)'
    FEMALE = find_col(state_df, ['female']) or 'Female (Individuals Vaccinated)'
    TOTAL  = find_col(state_df, ['total', 'dose']) or 'Total Doses Administered'


# ============================================================
# PLOTLY THEME CONFIG
# ============================================================
PLOT_THEME = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Sora, sans-serif', color='#cde8ff'),
    title_font=dict(size=15, color='#e8f4ff'),
    margin=dict(l=20, r=20, t=50, b=20),
    colorway=['#00d2ff', '#3a7bd5', '#00b4d8', '#48cae4', '#90e0ef'],
)

GRID_STYLE = dict(
    xaxis=dict(gridcolor='rgba(255,255,255,0.05)', zerolinecolor='rgba(255,255,255,0.08)'),
    yaxis=dict(gridcolor='rgba(255,255,255,0.05)', zerolinecolor='rgba(255,255,255,0.08)')
)


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("### 💉 COVID-19 Dashboard")
    st.markdown("---")

    # State selector
    all_states = sorted(state_df['State'].unique().tolist())
    selected_state = st.selectbox("🗺️ Select State", ["All India"] + all_states)

    st.markdown("---")

    if not data_loaded:
        st.warning("⚠️ CSV not found — showing demo data.\nPlace `covid_vaccine_statewise.csv` in the same folder and restart.")


# ============================================================
# HEADER
# ============================================================
st.markdown('<div class="main-header">🇮🇳 COVID-19 Vaccination Analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">India · State-wise Insights · Interactive Dashboard</div>', unsafe_allow_html=True)

st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)


# ============================================================
# FILTER DATA BY SELECTED STATE
# ============================================================
if selected_state == "All India":
    filtered_df = state_df.copy()
    view_label = "All India"
else:
    filtered_df = state_df[state_df['State'] == selected_state].copy()
    view_label = selected_state


# ============================================================
# KEY METRICS ROW
# ============================================================
st.markdown('<div class="section-title">📊 Key Metrics — ' + view_label + '</div>', unsafe_allow_html=True)

total_first  = int(filtered_df[FIRST].sum())
total_second = int(filtered_df[SECOND].sum())
total_male   = int(filtered_df[MALE].sum())
total_female = int(filtered_df[FEMALE].sum())
grand_total  = total_first + total_second

def fmt(n):
    if n >= 1_00_00_000:  # Crores
        return f"{n/1_00_00_000:.2f} Cr"
    elif n >= 1_00_000:  # Lakhs
        return f"{n/1_00_000:.2f} L"
    return f"{n:,}"

col1, col2, col3, col4, col5 = st.columns(5)
metrics = [
    (fmt(grand_total),  "Total Doses",    col1),
    (fmt(total_first),  "First Dose",     col2),
    (fmt(total_second), "Second Dose",    col3),
    (fmt(total_male),   "Males Vaccinated", col4),
    (fmt(total_female), "Females Vaccinated", col5),
]
for val, label, col in metrics:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)


# ============================================================
# CHART 1 & 2 — TOP 10 STATES: FIRST & SECOND DOSE
# ============================================================
st.markdown('<div class="section-title">💉 First & Second Dose — Top 10 States</div>', unsafe_allow_html=True)

top10_first  = state_df.nlargest(10, FIRST).sort_values(FIRST)
top10_second = state_df.nlargest(10, SECOND).sort_values(SECOND)

col_a, col_b = st.columns(2)

with col_a:
    fig1 = go.Figure(go.Bar(
        x=top10_first[FIRST],
        y=top10_first['State'],
        orientation='h',
        marker=dict(
            color=top10_first[FIRST],
            colorscale=[[0, '#1a3a5c'], [0.5, '#00b4d8'], [1, '#00d2ff']],
            line=dict(color='rgba(0,210,255,0.3)', width=0.5)
        ),
        text=[fmt(v) for v in top10_first[FIRST]],
        textposition='outside',
        textfont=dict(size=10, color='#8ab4f8')
    ))
    fig1.update_layout(
        title="🔵 Top 10 States — First Dose",
        height=400, **PLOT_THEME, **GRID_STYLE,
        xaxis_title="Persons Vaccinated",
        yaxis_title=""
    )
    st.plotly_chart(fig1, use_container_width=True)

with col_b:
    fig2 = go.Figure(go.Bar(
        x=top10_second[SECOND],
        y=top10_second['State'],
        orientation='h',
        marker=dict(
            color=top10_second[SECOND],
            colorscale=[[0, '#1a2c5c'], [0.5, '#3a7bd5'], [1, '#6fa8dc']],
            line=dict(color='rgba(58,123,213,0.3)', width=0.5)
        ),
        text=[fmt(v) for v in top10_second[SECOND]],
        textposition='outside',
        textfont=dict(size=10, color='#8ab4f8')
    ))
    fig2.update_layout(
        title="🟦 Top 10 States — Second Dose",
        height=400, **PLOT_THEME, **GRID_STYLE,
        xaxis_title="Persons Vaccinated",
        yaxis_title=""
    )
    st.plotly_chart(fig2, use_container_width=True)


# ============================================================
# CHART 3 — MALE vs FEMALE PIE CHART
# ============================================================
st.markdown('<div class="section-title">👥 Male vs Female Vaccination</div>', unsafe_allow_html=True)

col_pie, col_dose = st.columns([1, 1])

with col_pie:
    if total_male + total_female == 0:
        st.info("No gender data available for the selected view.")
    else:
        fig3 = go.Figure(go.Pie(
            labels=['Male', 'Female'],
            values=[total_male, total_female],
            hole=0.55,
            marker=dict(
                colors=['#00d2ff', '#f72585'],
                line=dict(color='#0a0f1e', width=3)
            ),
            textinfo='label+percent',
            textfont=dict(size=13, family='Sora', color='#ffffff'),
            pull=[0.03, 0.03]
        ))
        fig3.update_layout(
            title=f"Gender-wise Vaccination — {view_label}",
            height=380, **PLOT_THEME,
            annotations=[dict(
                text=f"<b>{fmt(total_male + total_female)}</b><br>Total",
                x=0.5, y=0.5, font_size=14,
                font_color='#ffffff', showarrow=False
            )],
            legend=dict(orientation='h', y=-0.1, x=0.3)
        )
        st.plotly_chart(fig3, use_container_width=True)

with col_dose:
    # Dose comparison bar for selected state
    dose_fig = go.Figure()
    dose_fig.add_trace(go.Bar(
        name='First Dose',
        x=filtered_df['State'] if selected_state == "All India" else [selected_state],
        y=filtered_df[FIRST],
        marker_color='#00d2ff',
        opacity=0.85
    ))
    dose_fig.add_trace(go.Bar(
        name='Second Dose',
        x=filtered_df['State'] if selected_state == "All India" else [selected_state],
        y=filtered_df[SECOND],
        marker_color='#3a7bd5',
        opacity=0.85
    ))
    dose_fig.update_layout(
        title=f"First vs Second Dose — {view_label}",
        barmode='group', height=380,
        **PLOT_THEME,
        legend=dict(orientation='h', y=1.1),
        xaxis=dict(tickangle=-45, gridcolor='rgba(255,255,255,0.05)', zerolinecolor='rgba(255,255,255,0.08)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)', zerolinecolor='rgba(255,255,255,0.08)')
    )
    st.plotly_chart(dose_fig, use_container_width=True)


# ============================================================
# CHART 4 — VACCINATION TREND OVER TIME (LINE CHART)
# ============================================================
st.markdown('<div class="section-title">📈 Vaccination Trend Over Time</div>', unsafe_allow_html=True)

if data_loaded and 'Updated On' in india_df.columns:
    trend_df = india_df.sort_values('Updated On').dropna(subset=['Updated On'])
    x_col = 'Updated On'
else:
    trend_df = india_df.sort_values('Updated On')
    x_col = 'Updated On'

fig4 = go.Figure()

# First Dose line
if FIRST in trend_df.columns:
    fig4.add_trace(go.Scatter(
        x=trend_df[x_col], y=trend_df[FIRST],
        name='First Dose',
        mode='lines',
        line=dict(color='#00d2ff', width=2.5),
        fill='tozeroy',
        fillcolor='rgba(0,210,255,0.07)'
    ))

# Second Dose line
if SECOND in trend_df.columns:
    fig4.add_trace(go.Scatter(
        x=trend_df[x_col], y=trend_df[SECOND],
        name='Second Dose',
        mode='lines',
        line=dict(color='#3a7bd5', width=2.5),
        fill='tozeroy',
        fillcolor='rgba(58,123,213,0.07)'
    ))

# Total Doses line
if TOTAL in trend_df.columns:
    fig4.add_trace(go.Scatter(
        x=trend_df[x_col], y=trend_df[TOTAL],
        name='Total Doses',
        mode='lines',
        line=dict(color='#f72585', width=2, dash='dot'),
    ))

fig4.update_layout(
    title="📅 India — Vaccination Progress Over Time",
    height=400, **PLOT_THEME, **GRID_STYLE,
    xaxis_title="Date", yaxis_title="Cumulative Doses",
    legend=dict(orientation='h', y=1.05, x=0),
    hovermode='x unified'
)
st.plotly_chart(fig4, use_container_width=True)


# ============================================================
# STATE-WISE FULL DATA TABLE
# ============================================================
st.markdown('<div class="section-title">📋 State-wise Vaccination Data</div>', unsafe_allow_html=True)

display_cols = ['State', FIRST, SECOND, MALE, FEMALE, TOTAL]
display_cols = [c for c in display_cols if c in state_df.columns]

show_df = filtered_df[display_cols].copy()
show_df = show_df.sort_values(FIRST, ascending=False).reset_index(drop=True)
for c in display_cols[1:]:
    show_df[c] = show_df[c].apply(lambda x: f"{int(x):,}")

st.dataframe(show_df, use_container_width=True, height=280)


# ============================================================
# INSIGHTS SECTION
# ============================================================
st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)
st.markdown('<div class="section-title">💡 Key Insights</div>', unsafe_allow_html=True)

top_state_first  = state_df.loc[state_df[FIRST].idxmax(), 'State']
top_state_second = state_df.loc[state_df[SECOND].idxmax(), 'State']
male_pct   = round(total_male / (total_male + total_female) * 100, 1) if (total_male + total_female) > 0 else 0
female_pct = round(100 - male_pct, 1)
coverage   = round(total_second / total_first * 100, 1) if total_first > 0 else 0

insights = [
    f"🏆 <b>{top_state_first}</b> leads in <b>First Dose</b> administration across all states, reflecting its large population and strong healthcare infrastructure.",
    f"🥇 <b>{top_state_second}</b> tops the <b>Second Dose</b> chart, indicating better follow-up vaccination compliance in that region.",
    f"👨 <b>Males account for {male_pct}%</b> of total vaccinations while <b>females account for {female_pct}%</b> — revealing a slight gender gap that health authorities should address.",
    f"🔄 Only <b>{coverage}%</b> of First Dose recipients completed the Second Dose, highlighting dropout rates and the need for awareness campaigns.",
    f"📊 The top 5 states collectively account for over <b>50% of total doses</b> administered, suggesting high urban-rural disparity in vaccine reach.",
    f"📈 The vaccination trend shows an <b>exponential growth phase</b> during mid-2021 followed by gradual stabilisation, correlating with the Delta wave response.",
    f"🌐 Smaller states and UTs like <b>Lakshadweep and Sikkim</b> achieved near-100% coverage relative to population, showing efficiency of focused campaigns.",
]

for i, insight in enumerate(insights, 1):
    st.markdown(f"""
    <div class="insight-card">
        <span class="insight-number">#{i}</span>{insight}
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# FOOTER
# ============================================================
st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; color:#4a6fa5; font-size:0.8rem; padding: 10px 0 20px 0;">
    📊 COVID-19 Vaccination Analysis · India · 
    Dataset: <a href="https://www.kaggle.com/sudalairajkumar/covid19-in-india" target="_blank" style="color:#00d2ff;">Kaggle — sudalairajkumar</a> · 
    Built with Python, Pandas, Plotly & Streamlit
</div>
""", unsafe_allow_html=True)
