# ⚡ Energy Analytics Dashboard

**AI-powered variance commentary and anomaly detection for energy operations**

Built with Python · Streamlit · Anthropic Claude API · Pandas · Matplotlib

> *Developed as a portfolio project demonstrating agentic AI automation applied to energy sector analytics — directly aligned with digitalization roles in the energy industry (e.g. Siemens Energy AI Digitalization Associate).*

---

## What it does

1. **Ingests** monthly energy data (consumption, generation mix, CO₂ intensity, price)
2. **Detects anomalies** using rolling z-score analysis across all KPIs
3. **Visualises** trends in an interactive 4-panel dashboard (consumption, generation mix, renewables/CO₂, pricing)
4. **Calls Claude AI** to generate structured management-ready variance commentary with:
   - Executive summary
   - KPI analysis with MoM change commentary
   - Anomaly explanations
   - Decarbonization progress assessment
   - Actionable recommendations
5. **Exports** a formatted PDF report + JSON data summary

## Tech Stack

| Component | Technology |
|---|---|
| UI / Dashboard | Streamlit |
| AI Commentary | Anthropic Claude (claude-sonnet-4) |
| Data Processing | Pandas, NumPy |
| Visualisation | Matplotlib |
| PDF Export | ReportLab |
| Language | Python 3.10+ |

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/vercws/energy-analytics-dashboard
cd energy-analytics-dashboard

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

Enter your [Anthropic API key](https://console.anthropic.com) in the sidebar and click **Generate Commentary**.

## CSV Format

To use your own data, upload a CSV with these columns:

| Column | Unit | Example |
|---|---|---|
| Month | YYYY-MM-DD | 2024-01-01 |
| Total_Consumption_GWh | GWh | 4250.3 |
| Gas_Generation_GWh | GWh | 1730.9 |
| Solar_Generation_GWh | GWh | 426.5 |
| Wind_Generation_GWh | GWh | 975.2 |
| CO2_Intensity_gCO2_kWh | gCO₂/kWh | 320.1 |
| Avg_Price_EUR_MWh | EUR/MWh | 106.22 |
| Renewables_Share_pct | % | 33.0 |

A sample dataset generator (`sample_data.py`) is included for demo purposes.

## Author

**Wiktoria Skukowska** — Applied Computer Science (M.Sc.), PWr Wrocław  
[github.com/vercws](https://github.com/vercws) · [LinkedIn](https://linkedin.com/in/wiktoria-skukowska-b41b153b6)
