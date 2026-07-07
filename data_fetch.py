"""
fetch_energy_data.py
Pulls real monthly EU electricity data from Eurostat's free public API
(no key/registration needed) and reshapes it into the format required
by the Energy Analytics Dashboard (REQUIRED_COLS in app.py).

Data sources:
- Generation mix (Gas / Solar / Wind), monthly, GWh  -> Eurostat nrg_cb_pem
- Total consumption, monthly, GWh                    -> Eurostat nrg_cb_em
- CO2 intensity (g CO2/kWh)                          -> computed from the
  generation mix using standard emission factors (Eurostat doesn't publish
  a ready-made monthly CO2-intensity series)
- Avg price EUR/MWh                                  -> ESTIMATED, not real.
  Eurostat only has electricity prices at semi-annual resolution, and true
  monthly day-ahead prices live on ENTSO-E (which requires a manual API
  token request that can take a few days to approve). To keep this script
  usable out of the box, price is modelled as a function of gas share and
  renewables share (more gas in the mix -> higher price). Swap this out
  for real ENTSO-E prices later if you want full data integrity.

Usage:
    pip install requests pandas --break-system-packages
    python fetch_energy_data.py --country PL --start 2023-01
"""

import argparse
import sys
import requests
import pandas as pd

BASE_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"

# Approximate emission factors, g CO2-eq per kWh generated (typical literature values)
EMISSION_FACTORS = {
    "gas": 490.0,
    "solar": 41.0,
    "wind": 11.0,
    "other": 350.0,  # fallback for the residual (coal/oil/other thermal/nuclear mix)
}


def fetch_jsonstat(dataset_code: str, params: dict) -> dict:
    url = f"{BASE_URL}/{dataset_code}"
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def jsonstat_to_series_by_label(data: dict, label_dim: str) -> dict:
    """
    Parses a JSON-stat 2.0 response into {label: pandas.Series indexed by month}.
    label_dim is the dimension whose categories we want to split by (e.g. 'siec').
    """
    dims = data["dimension"]
    dim_order = data["id"]
    sizes = data["size"]

    # time index (month strings, e.g. '2023M01')
    time_categories = dims["time"]["category"]["index"]
    time_labels = sorted(time_categories, key=lambda k: time_categories[k])

    label_categories = dims[label_dim]["category"]
    label_index = label_categories["index"]          # code -> position
    label_names = label_categories.get("label", {})  # code -> human label

    values = data["value"]  # dict: flat-index(str) -> value, sparse

    # Compute strides for each dimension to map (i0, i1, ...) -> flat index
    strides = [1] * len(dim_order)
    for i in range(len(dim_order) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]

    label_dim_pos = dim_order.index(label_dim)
    time_dim_pos = dim_order.index("time")

    # All other dimensions are assumed fixed to a single filtered value (index 0)
    base_indices = [0] * len(dim_order)

    result = {}
    for code, label_idx in label_index.items():
        series = {}
        for t_code, t_idx in time_categories.items():
            idx = list(base_indices)
            idx[label_dim_pos] = label_idx
            idx[time_dim_pos] = t_idx
            flat = sum(idx[d] * strides[d] for d in range(len(dim_order)))
            v = values.get(str(flat))
            if v is not None:
                series[t_code] = v
        if series:
            name = label_names.get(code, code)
            result[name] = pd.Series(series).sort_index()
    return result


def month_str_to_timestamp(s: str) -> pd.Timestamp:
    # Eurostat monthly time codes can appear as '2023-01' or '2023M01'
    # depending on endpoint/version, so handle both.
    s = str(s)
    if "M" in s:
        year, month = s.split("M")
    elif "-" in s:
        year, month = s.split("-")
    else:
        raise ValueError(f"Unrecognized Eurostat time code format: {s!r}")
    return pd.Timestamp(year=int(year), month=int(month), day=1)


def fetch_generation_mix(country: str, start: str) -> pd.DataFrame:
    params = {
        "format": "JSON",
        "lang": "EN",
        "freq": "M",
        "unit": "GWH",
        "geo": country,
        "sinceTimePeriod": start,
    }
    data = fetch_jsonstat("nrg_cb_pem", params)
    series_by_label = jsonstat_to_series_by_label(data, "siec")

    def find(*keywords):
        for label, series in series_by_label.items():
            low = label.lower()
            if all(k in low for k in keywords):
                return series
        return None

    gas = find("natural gas")
    solar = find("solar")
    wind = find("wind")

    if gas is None or solar is None or wind is None:
        print("WARNING: could not find one of Gas/Solar/Wind labels in the Eurostat "
              "response. Available labels were:", list(series_by_label.keys()),
              file=sys.stderr)

    df = pd.DataFrame({
        "Gas_Generation_GWh": gas,
        "Solar_Generation_GWh": solar,
        "Wind_Generation_GWh": wind,
    })
    df.index = [month_str_to_timestamp(i) for i in df.index]
    df = df.sort_index()
    return df


def not_pumped(x):
    return x


def fetch_consumption(country: str, start: str) -> pd.Series:
    params = {
        "format": "JSON",
        "lang": "EN",
        "freq": "M",
        "unit": "GWH",
        "geo": country,
        "sinceTimePeriod": start,
    }
    data = fetch_jsonstat("nrg_cb_em", params)
    # The relevant breakdown dimension in nrg_cb_em is usually 'nrg_bal'
    bal_dim = "nrg_bal" if "nrg_bal" in data["dimension"] else list(
        d for d in data["dimension"] if d not in ("freq", "unit", "geo", "time")
    )[0]
    series_by_label = jsonstat_to_series_by_label(data, bal_dim)

    consumption = None
    for label, series in series_by_label.items():
        low = label.lower()
        if "final consumption" in low or "gross electricity consumption" in low:
            consumption = series
            break
    if consumption is None:
        # Eurostat's default view for nrg_cb_em doesn't include a "final
        # consumption" row — "Available to internal market" (supply minus
        # exports, pumped-storage input, and distribution losses) is the
        # standard balance-sheet proxy for domestic electricity consumption.
        for label, series in series_by_label.items():
            if "available to internal market" in label.lower():
                consumption = series
                break
    if consumption is None:
        print("WARNING: could not find a consumption label. Available labels were:",
              list(series_by_label.keys()), file=sys.stderr)
        return pd.Series(dtype=float)

    consumption.index = [month_str_to_timestamp(i) for i in consumption.index]
    return consumption.sort_index()


def build_dataset(country: str, start: str) -> pd.DataFrame:
    gen = fetch_generation_mix(country, start)
    cons = fetch_consumption(country, start)

    df = gen.copy()
    df["Total_Consumption_GWh"] = cons

    # Drop months with missing core data
    df = df.dropna(subset=["Gas_Generation_GWh", "Solar_Generation_GWh",
                            "Wind_Generation_GWh", "Total_Consumption_GWh"])

    total_gen = (df["Gas_Generation_GWh"] + df["Solar_Generation_GWh"]
                 + df["Wind_Generation_GWh"])
    other_gen = (df["Total_Consumption_GWh"] - total_gen).clip(lower=0)

    df["Renewables_Share_pct"] = (
        (df["Solar_Generation_GWh"] + df["Wind_Generation_GWh"])
        / df["Total_Consumption_GWh"] * 100
    ).round(1)

    # CO2 intensity: weighted average of emission factors across the mix
    weighted_emissions = (
        df["Gas_Generation_GWh"] * EMISSION_FACTORS["gas"]
        + df["Solar_Generation_GWh"] * EMISSION_FACTORS["solar"]
        + df["Wind_Generation_GWh"] * EMISSION_FACTORS["wind"]
        + other_gen * EMISSION_FACTORS["other"]
    )
    df["CO2_Intensity_gCO2_kWh"] = (
        weighted_emissions / df["Total_Consumption_GWh"]
    ).round(1)

    # Estimated price: base price + gas-share premium - renewables discount
    gas_share = (df["Gas_Generation_GWh"] / df["Total_Consumption_GWh"]).clip(0, 1)
    df["Avg_Price_EUR_MWh"] = (
        60 + gas_share * 90 - (df["Renewables_Share_pct"] / 100) * 25
    ).round(2)

    df = df.reset_index().rename(columns={"index": "Month"})
    cols = ["Month", "Total_Consumption_GWh", "Gas_Generation_GWh",
            "Solar_Generation_GWh", "Wind_Generation_GWh",
            "CO2_Intensity_gCO2_kWh", "Avg_Price_EUR_MWh", "Renewables_Share_pct"]
    return df[cols]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--country", default="PL", help="Eurostat geo code, e.g. PL, DE, FR")
    parser.add_argument("--start", default="2023-01", help="Start period, e.g. 2023-01")
    parser.add_argument("--out", default="real_energy_data.csv")
    args = parser.parse_args()

    df = build_dataset(args.country, args.start)
    if df.empty:
        print("No data returned — check country code and start date, or see warnings above.",
              file=sys.stderr)
        sys.exit(1)

    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} months of data to {args.out}")
    print(df.tail())