"""
Energy Analytics Dashboard — AI-Powered Variance Commentary
Built with Streamlit + Claude API + Pandas + Matplotlib

Author: Wiktoria Skukowska
Description: Automated energy data analysis tool that ingests monthly energy
             production/consumption data, detects anomalies, visualises trends,
             and uses Claude AI to generate structured variance commentary —
             mimicking FP&A-style reporting for energy operations teams.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from io import BytesIO, StringIO
import anthropic
import json
from datetime import datetime

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Energy Analytics Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .metric-card {
        background: linear-gradient(135deg, #1b1534 0%, #2a2060 100%);
        border: 1px solid #00d7a0;
        border-radius: 10px;
        padding: 18px 20px;
        margin: 6px 0;
    }
    .metric-value { font-size: 1.8rem; font-weight: 700; color: #00d7a0; }
    .metric-label { font-size: 0.82rem; color: #aab7b8; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-delta-pos { color: #00d7a0; font-size: 0.85rem; }
    .metric-delta-neg { color: #ff6b6b; font-size: 0.85rem; }
    .commentary-box {
        background: #1b1534;
        border-left: 4px solid #00d7a0;
        border-radius: 6px;
        padding: 20px 24px;
        margin: 12px 0;
        white-space: pre-wrap;
        font-size: 0.92rem;
        line-height: 1.6;
        color: #e8e8e8;
    }
    .anomaly-badge {
        background: #ff6b6b22;
        border: 1px solid #ff6b6b;
        border-radius: 4px;
        padding: 2px 8px;
        font-size: 0.78rem;
        color: #ff6b6b;
        margin-left: 8px;
    }
    .section-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #00d7a0;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        border-bottom: 1px solid #2a2060;
        padding-bottom: 6px;
        margin: 20px 0 12px 0;
    }
    div[data-testid="stSidebar"] { background-color: #1b1534; }
    .stButton > button {
        background: linear-gradient(135deg, #1b1534, #2a2060);
        border: 1px solid #00d7a0;
        color: #00d7a0;
        font-weight: 600;
        border-radius: 6px;
        padding: 10px 24px;
        width: 100%;
        transition: all 0.2s;
    }
    .stButton > button:hover { background: #00d7a0; color: #1b1534; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────────
REQUIRED_COLS = [
    "Month", "Total_Consumption_GWh", "Gas_Generation_GWh",
    "Solar_Generation_GWh", "Wind_Generation_GWh",
    "CO2_Intensity_gCO2_kWh", "Avg_Price_EUR_MWh", "Renewables_Share_pct"
]

def detect_anomalies(series: pd.Series, z_threshold: float = 1.8) -> pd.Series:
    """Flag values more than z_threshold standard deviations from rolling mean."""
    rolling_mean = series.rolling(3, min_periods=1).mean()
    rolling_std  = series.rolling(3, min_periods=1).std().fillna(series.std())
    z = (series - rolling_mean) / rolling_std.replace(0, np.nan).fillna(1)
    return z.abs() > z_threshold

def compute_mom_change(df: pd.DataFrame, col: str) -> float:
    """Month-over-month % change for the latest period."""
    if len(df) < 2:
        return 0.0
    return (df[col].iloc[-1] - df[col].iloc[-2]) / df[col].iloc[-2] * 100

def make_chart(df: pd.DataFrame) -> plt.Figure:
    """Generate a 2×2 dashboard chart."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), facecolor="#0f1117")
    fig.subplots_adjust(hspace=0.42, wspace=0.32)
    TEAL, RED, ORANGE, PURPLE = "#00d7a0", "#ff6b6b", "#ffaa44", "#8b7fd4"

    months = df["Month"]
    anomaly_consumption = detect_anomalies(df["Total_Consumption_GWh"])

    # 1 — Total consumption
    ax = axes[0, 0]
    ax.set_facecolor("#1b1534")
    ax.plot(months, df["Total_Consumption_GWh"], color=TEAL, lw=2, marker="o", ms=4)
    ax.scatter(months[anomaly_consumption], df["Total_Consumption_GWh"][anomaly_consumption],
               color=RED, zorder=5, s=60, label="Anomaly")
    ax.set_title("Total Consumption (GWh)", color="white", fontsize=10, pad=8)
    ax.tick_params(colors="#aab7b8", labelsize=7.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)
    for spine in ax.spines.values(): spine.set_color("#2a2060")
    if anomaly_consumption.any():
        ax.legend(fontsize=7, labelcolor="white", framealpha=0)

    # 2 — Generation mix stacked area
    ax = axes[0, 1]
    ax.set_facecolor("#1b1534")
    ax.stackplot(months,
                 df["Solar_Generation_GWh"],
                 df["Wind_Generation_GWh"],
                 df["Gas_Generation_GWh"],
                 labels=["Solar", "Wind", "Gas"],
                 colors=["#ffaa44", TEAL, "#8b7fd4"], alpha=0.82)
    ax.set_title("Generation Mix (GWh)", color="white", fontsize=10, pad=8)
    ax.tick_params(colors="#aab7b8", labelsize=7.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)
    ax.legend(fontsize=7, labelcolor="white", framealpha=0, loc="upper left")
    for spine in ax.spines.values(): spine.set_color("#2a2060")

    # 3 — Renewables share % + CO2 intensity (dual axis)
    ax = axes[1, 0]
    ax2 = ax.twinx()
    ax.set_facecolor("#1b1534")
    ax2.set_facecolor("#1b1534")
    ax.fill_between(months, df["Renewables_Share_pct"], alpha=0.3, color=TEAL)
    ax.plot(months, df["Renewables_Share_pct"], color=TEAL, lw=2, label="Renewables %")
    ax2.plot(months, df["CO2_Intensity_gCO2_kWh"], color=RED, lw=1.5, ls="--", label="CO₂ g/kWh")
    ax.set_title("Renewables Share & CO₂ Intensity", color="white", fontsize=10, pad=8)
    ax.tick_params(colors="#aab7b8", labelsize=7.5)
    ax2.tick_params(colors=RED, labelsize=7.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7, labelcolor="white", framealpha=0, loc="upper left")
    for spine in ax.spines.values(): spine.set_color("#2a2060")
    for spine in ax2.spines.values(): spine.set_color("#2a2060")

    # 4 — Average price EUR/MWh bar
    ax = axes[1, 1]
    ax.set_facecolor("#1b1534")
    colors_bar = [TEAL if v <= df["Avg_Price_EUR_MWh"].median() else ORANGE
                  for v in df["Avg_Price_EUR_MWh"]]
    ax.bar(months, df["Avg_Price_EUR_MWh"], color=colors_bar, width=20, alpha=0.85)
    ax.axhline(df["Avg_Price_EUR_MWh"].median(), color="white", lw=1, ls=":", alpha=0.5)
    ax.set_title("Avg Price (EUR/MWh)", color="white", fontsize=10, pad=8)
    ax.tick_params(colors="#aab7b8", labelsize=7.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)
    for spine in ax.spines.values(): spine.set_color("#2a2060")

    fig.suptitle("Energy Analytics Dashboard", color="white", fontsize=13, fontweight="bold", y=1.01)
    return fig

def build_analysis_payload(df: pd.DataFrame) -> dict:
    """Prepare structured data summary for Claude."""
    latest = df.iloc[-1]
    prev   = df.iloc[-2] if len(df) > 1 else df.iloc[-1]
    period_str = f"{df['Month'].iloc[0].strftime('%b %Y')} – {df['Month'].iloc[-1].strftime('%b %Y')}"

    anomalies = []
    for col in ["Total_Consumption_GWh", "Gas_Generation_GWh",
                "Solar_Generation_GWh", "Wind_Generation_GWh", "Avg_Price_EUR_MWh"]:
        flags = detect_anomalies(df[col])
        for idx in df.index[flags]:
            anomalies.append({
                "month": df.loc[idx, "Month"].strftime("%b %Y"),
                "metric": col,
                "value": float(df.loc[idx, col]),
                "avg": round(float(df[col].mean()), 1)
            })

    return {
        "period": period_str,
        "months_of_data": len(df),
        "latest_month": latest["Month"].strftime("%B %Y"),
        "kpis": {
            "total_consumption_GWh": {
                "latest": float(latest["Total_Consumption_GWh"]),
                "mom_change_pct": round(compute_mom_change(df, "Total_Consumption_GWh"), 1),
                "avg_12m": round(float(df["Total_Consumption_GWh"].mean()), 1),
            },
            "renewables_share_pct": {
                "latest": float(latest["Renewables_Share_pct"]),
                "mom_change_pct": round(compute_mom_change(df, "Renewables_Share_pct"), 1),
                "min": round(float(df["Renewables_Share_pct"].min()), 1),
                "max": round(float(df["Renewables_Share_pct"].max()), 1),
            },
            "co2_intensity_gCO2_kWh": {
                "latest": float(latest["CO2_Intensity_gCO2_kWh"]),
                "mom_change_pct": round(compute_mom_change(df, "CO2_Intensity_gCO2_kWh"), 1),
                "trend": "improving" if df["CO2_Intensity_gCO2_kWh"].iloc[-1] < df["CO2_Intensity_gCO2_kWh"].iloc[0] else "worsening",
            },
            "avg_price_EUR_MWh": {
                "latest": float(latest["Avg_Price_EUR_MWh"]),
                "mom_change_pct": round(compute_mom_change(df, "Avg_Price_EUR_MWh"), 1),
                "avg_period": round(float(df["Avg_Price_EUR_MWh"].mean()), 2),
            },
            "gas_generation_GWh": {
                "latest": float(latest["Gas_Generation_GWh"]),
                "share_of_consumption_pct": round(float(latest["Gas_Generation_GWh"] / latest["Total_Consumption_GWh"] * 100), 1),
            },
        },
        "anomalies_detected": anomalies,
        "seasonal_pattern": "Winter-peak demand profile observed" if df.loc[df["Total_Consumption_GWh"].idxmax(), "Month"].month in [12, 1, 2] else "Non-standard seasonal pattern",
    }

def call_claude(payload: dict, api_key: str) -> str:
    """Call Claude API to generate structured variance commentary."""
    client = anthropic.Anthropic(api_key=api_key)
    prompt = f"""You are an energy sector analyst at a major power generation company (similar to Siemens Energy).
You have received the following structured data summary from an automated analytics pipeline:

{json.dumps(payload, indent=2)}

Generate a professional variance commentary report with the following sections:

**EXECUTIVE SUMMARY**
2-3 sentences covering the key story of the period.

**KEY PERFORMANCE INDICATORS**
Bullet-point commentary on each KPI: consumption, renewables share, CO₂ intensity, price, gas generation.
For each: state the value, the MoM change, and what it means operationally.

**ANOMALY ANALYSIS**
If anomalies were detected, explain each one and its likely cause. If none, state that all metrics are within normal variance bands.

**DECARBONIZATION PROGRESS**
Comment specifically on the CO₂ trajectory and renewables share trend — are we moving in the right direction?

**RECOMMENDATIONS**
2-3 concrete, actionable recommendations for the operations/digitalization team based on the data.

Write in a professional tone suitable for senior management. Be specific with numbers. Keep the total length to ~350 words."""

    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text

from xml.sax.saxutils import escape

def markdown_bold_to_reportlab(text: str) -> str:
    """Converts **bold** markdown to ReportLab <b>bold</b> tags correctly,
    alternating open/close, and escapes special XML chars (&, <, >)."""
    parts = text.split("**")
    parts = [escape(p) for p in parts]
    result = ""
    for i, part in enumerate(parts):
        result += f"<b>{part}</b>" if i % 2 == 1 else part
    return result


def export_pdf(commentary: str, df: pd.DataFrame, fig: plt.Figure) -> bytes:
    """Generate a downloadable PDF report."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, HRFlowable
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT, TA_CENTER

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)

    styles = getSampleStyleSheet()
    TEAL_COLOR = colors.HexColor("#00d7a0")
    DARK_COLOR = colors.HexColor("#1b1534")

    title_style = ParagraphStyle("title", parent=styles["Title"],
                                 textColor=DARK_COLOR, fontSize=18, spaceAfter=4)
    subtitle_style = ParagraphStyle("sub", parent=styles["Normal"],
                                    textColor=colors.grey, fontSize=9, spaceAfter=16)
    body_style = ParagraphStyle("body", parent=styles["Normal"],
                                fontSize=9, leading=14, spaceAfter=8)

    story = []
    story.append(Paragraph("⚡ Energy Analytics Report", title_style))
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%d %B %Y, %H:%M')}  |  "
        f"Period: {df['Month'].iloc[0].strftime('%b %Y')} – {df['Month'].iloc[-1].strftime('%b %Y')}  |  "
        f"Powered by Claude AI",
        subtitle_style
    ))
    story.append(HRFlowable(width="100%", thickness=1, color=TEAL_COLOR, spaceAfter=12))

    # KPI table
    latest = df.iloc[-1]
    kpi_data = [
        ["Metric", "Latest Value", "MoM Change"],
        ["Total Consumption", f"{latest['Total_Consumption_GWh']:,.0f} GWh",
         f"{compute_mom_change(df, 'Total_Consumption_GWh'):+.1f}%"],
        ["Renewables Share", f"{latest['Renewables_Share_pct']:.1f}%",
         f"{compute_mom_change(df, 'Renewables_Share_pct'):+.1f}pp"],
        ["CO₂ Intensity", f"{latest['CO2_Intensity_gCO2_kWh']:.0f} g/kWh",
         f"{compute_mom_change(df, 'CO2_Intensity_gCO2_kWh'):+.1f}%"],
        ["Avg Price", f"€{latest['Avg_Price_EUR_MWh']:.2f}/MWh",
         f"{compute_mom_change(df, 'Avg_Price_EUR_MWh'):+.1f}%"],
    ]
    t = Table(kpi_data, colWidths=[5*cm, 4*cm, 3.5*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (-1,0),  DARK_COLOR),
        ("TEXTCOLOR",    (0,0), (-1,0),  TEAL_COLOR),
        ("FONTSIZE",     (0,0), (-1,-1), 8),
        ("FONTNAME",     (0,0), (-1,0),  "Helvetica-Bold"),
        ("ALIGN",        (1,0), (-1,-1), "CENTER"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1), [colors.HexColor("#f8f8ff"), colors.white]),
        ("GRID",         (0,0), (-1,-1), 0.5, colors.HexColor("#ddddee")),
        ("BOTTOMPADDING",(0,0), (-1,-1), 6),
        ("TOPPADDING",   (0,0), (-1,-1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 14))

    # Chart
    img_buf = BytesIO()
    fig.savefig(img_buf, format="png", dpi=130, bbox_inches="tight",
                facecolor="#0f1117")
    img_buf.seek(0)
    story.append(Image(img_buf, width=16*cm, height=8.5*cm))
    story.append(Spacer(1, 14))

    # Commentary
    story.append(HRFlowable(width="100%", thickness=1, color=TEAL_COLOR, spaceAfter=10))
    story.append(Paragraph("AI-Generated Variance Commentary", title_style))
    for line in commentary.split("\n"):
        if line.strip():
            story.append(Paragraph(markdown_bold_to_reportlab(line), body_style))

    story.append(Spacer(1, 20))
    story.append(Paragraph(
        "This report was automatically generated by the Energy Analytics Dashboard. "
        "AI commentary powered by Anthropic Claude. For internal use only.",
        ParagraphStyle("footer", parent=styles["Normal"],
                       textColor=colors.grey, fontSize=7, alignment=TA_CENTER)
    ))

    doc.build(story)
    buf.seek(0)
    return buf.read()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Energy Analytics")
    st.markdown("---")
    st.markdown("### Configuration")

    api_key = st.text_input(
        "Anthropic API Key",
        type="password",
        placeholder="sk-ant-...",
        help="Your Anthropic API key. Get one at console.anthropic.com"
    )

    st.markdown("---")
    st.markdown("### Data Source")
    data_source = st.radio(
        "Choose input",
        ["Use sample dataset", "Upload CSV"],
        index=0
    )

    if data_source == "Upload CSV":
        uploaded = st.file_uploader(
            "Upload energy CSV",
            type=["csv"],
            help=f"Required columns: {', '.join(REQUIRED_COLS)}"
        )
    else:
        uploaded = None

    st.markdown("---")
    st.markdown("### Analysis Window")
    n_months = st.slider("Months to analyse", min_value=3, max_value=24, value=12)

    st.markdown("---")
    st.markdown(
        "<div style='color:#aab7b8; font-size:0.78rem;'>"
        "Built by Wiktoria Skukowska<br>"
        "Stack: Python · Streamlit · Claude API · Pandas · Matplotlib<br><br>"
        "🔗 github.com/vercws"
        "</div>", unsafe_allow_html=True
    )

# ── Main app ───────────────────────────────────────────────────────────────────
st.markdown("# ⚡ Energy Analytics Dashboard")
st.markdown("*AI-powered variance commentary and anomaly detection for energy operations*")
st.markdown("---")

# Load data
from sample_data import generate_sample_data

if data_source == "Upload CSV" and uploaded is not None:
    try:
        df_raw = pd.read_csv(uploaded, parse_dates=["Month"])
        missing = [c for c in REQUIRED_COLS if c not in df_raw.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
            st.stop()
        df = df_raw.tail(n_months).reset_index(drop=True)
        st.success(f"✅ Loaded {len(df)} months of data from upload.")
    except Exception as e:
        st.error(f"Could not parse file: {e}")
        st.stop()
else:
    df_raw = generate_sample_data()
    df = df_raw.tail(n_months).reset_index(drop=True)
    st.info("📊 Using sample dataset (24 months of synthetic EU energy data). Upload your own CSV via the sidebar.")

# ── KPI cards row ──────────────────────────────────────────────────────────────
latest = df.iloc[-1]
col1, col2, col3, col4 = st.columns(4)

def kpi_card(col, label, value, delta, unit=""):
    delta_class = "metric-delta-pos" if delta >= 0 else "metric-delta-neg"
    arrow = "▲" if delta >= 0 else "▼"
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}{unit}</div>
        <div class="{delta_class}">{arrow} {abs(delta):.1f}% MoM</div>
    </div>""", unsafe_allow_html=True)

kpi_card(col1, "Total Consumption", f"{latest['Total_Consumption_GWh']:,.0f}", compute_mom_change(df, "Total_Consumption_GWh"), " GWh")
kpi_card(col2, "Renewables Share",  f"{latest['Renewables_Share_pct']:.1f}",   compute_mom_change(df, "Renewables_Share_pct"),  "%")
kpi_card(col3, "CO₂ Intensity",     f"{latest['CO2_Intensity_gCO2_kWh']:.0f}", compute_mom_change(df, "CO2_Intensity_gCO2_kWh"), " g/kWh")
kpi_card(col4, "Avg Price",         f"€{latest['Avg_Price_EUR_MWh']:.1f}",      compute_mom_change(df, "Avg_Price_EUR_MWh"),    "/MWh")

st.markdown("")

# ── Anomaly warnings ───────────────────────────────────────────────────────────
anomaly_cols = ["Total_Consumption_GWh", "Gas_Generation_GWh", "Avg_Price_EUR_MWh"]
any_anomaly = False
for col in anomaly_cols:
    flags = detect_anomalies(df[col])
    if flags.any():
        any_anomaly = True
        months_flagged = df.loc[flags, "Month"].dt.strftime("%b %Y").tolist()
        st.warning(f"⚠️ **Anomaly detected** in {col.replace('_', ' ')}: {', '.join(months_flagged)}")

if not any_anomaly:
    st.success("✅ No anomalies detected — all metrics within normal variance bands.")

# ── Charts ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Trend Analysis</div>', unsafe_allow_html=True)
fig = make_chart(df)
st.pyplot(fig, use_container_width=True)

# ── Data table (collapsible) ───────────────────────────────────────────────────
with st.expander("📋 View raw data table"):
    display_df = df.copy()
    display_df["Month"] = display_df["Month"].dt.strftime("%b %Y")
    st.dataframe(display_df, use_container_width=True)

# ── AI Commentary ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">AI-Generated Variance Commentary</div>', unsafe_allow_html=True)

col_left, col_right = st.columns([2, 1])
with col_left:
    st.markdown(
        "Click **Generate Commentary** to send the data summary to Claude and receive "
        "a structured management report with KPI analysis, anomaly explanations, and recommendations."
    )
with col_right:
    generate_btn = st.button("🤖 Generate Commentary", use_container_width=True)

if generate_btn:
    if not api_key:
        st.error("Please enter your Anthropic API key in the sidebar.")
    else:
        with st.spinner("Analysing data and generating commentary..."):
            try:
                payload  = build_analysis_payload(df)
                commentary = call_claude(payload, api_key)
                st.session_state["commentary"] = commentary
                st.session_state["payload"]    = payload
            except anthropic.AuthenticationError:
                st.error("Invalid API key. Please check your Anthropic API key.")
            except Exception as e:
                st.error(f"API error: {e}")

if "commentary" in st.session_state:
    st.markdown(
        f'<div class="commentary-box">{st.session_state["commentary"]}</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.markdown("### 📥 Export Report")
    col_dl1, col_dl2 = st.columns(2)

    with col_dl1:
        try:
            pdf_bytes = export_pdf(st.session_state["commentary"], df, fig)
            st.download_button(
                "⬇️ Download PDF Report",
                data=pdf_bytes,
                file_name=f"energy_report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        except Exception as e:
            st.error(f"PDF generation failed: {e}")

    with col_dl2:
        json_str = json.dumps(st.session_state["payload"], indent=2)
        st.download_button(
            "⬇️ Download Data JSON",
            data=json_str,
            file_name=f"energy_summary_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
            mime="application/json",
            use_container_width=True
        )
