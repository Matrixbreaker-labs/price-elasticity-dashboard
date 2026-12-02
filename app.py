import io
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import streamlit as st
from typing import Optional
from pydantic import BaseModel, Field, ValidationError

# Page Configuration
st.set_page_config(
    page_title="Enterprise Price Elasticity & Profit Optimizer",
    page_icon="📈",
    layout="wide"
)

# 1. Data Validation Schema
class SalesRecordSchemaV3(BaseModel):
    sku: str = Field(default="DEFAULT_PRODUCT")
    unit_price: float = Field(..., gt=0)
    units_sold: int = Field(..., gt=0)
    unit_cost: float = Field(..., gt=0)
    ad_spend: Optional[float] = Field(default=None, ge=0)
    competitor_price: Optional[float] = Field(default=None, gt=0)

# 2. Outlier Removal Helper
def remove_outliers(df: pd.DataFrame, column: str) -> pd.DataFrame:
    if len(df) < 8:
        return df
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

# 3. Sample Data Generator
def generate_sample_data() -> pd.DataFrame:
    np.random.seed(42)
    data = []
    products = [
        {"sku": "LAPTOP_STAND", "base_price": 45, "cost": 18, "elasticity": -1.8},
        {"sku": "WIRELESS_MOUSE", "base_price": 25, "cost": 9, "elasticity": -1.2},
        {"sku": "USB_C_HUB", "base_price": 35, "cost": 14, "elasticity": -2.2},
    ]
    for prod in products:
        for _ in range(15):
            price = round(prod["base_price"] * np.random.uniform(0.8, 1.25), 2)
            ad_spend = round(np.random.uniform(200, 1000), 2)
            comp_price = round(prod["base_price"] * np.random.uniform(0.85, 1.2), 2)
            demand = int(
                5000 * (price ** prod["elasticity"]) * (ad_spend ** 0.25) * (comp_price ** 0.4) * np.random.uniform(0.9, 1.1)
            )
            data.append({
                "sku": prod["sku"],
                "unit_price": price,
                "units_sold": max(10, demand),
                "unit_cost": prod["cost"],
                "ad_spend": ad_spend,
                "competitor_price": comp_price
            })
    return pd.DataFrame(data)

# 4. Core Econometric Engine
def run_elasticity_model(raw_df: pd.DataFrame, filter_outliers: bool, max_price_change_pct: float, min_margin_pct: float):
    raw_df.columns = [str(col).strip().lower() for col in raw_df.columns]
    if "product_id" in raw_df.columns and "sku" not in raw_df.columns:
        raw_df.rename(columns={"product_id": "sku"}, inplace=True)

    required_cols = {"unit_price", "units_sold", "unit_cost"}
    if not required_cols.issubset(set(raw_df.columns)):
        return None, None, f"Missing required columns: {required_cols}"

    valid_records = []
    for _, row in raw_df.iterrows():
        try:
            record = SalesRecordSchemaV3(
                sku=str(row["sku"]).strip() if "sku" in raw_df.columns and pd.notna(row["sku"]) else "MAIN_PRODUCT",
                unit_price=float(row["unit_price"]),
                units_sold=int(float(row["units_sold"])),
                unit_cost=float(row["unit_cost"]),
                ad_spend=float(row["ad_spend"]) if "ad_spend" in raw_df.columns and pd.notna(row["ad_spend"]) else None,
                competitor_price=float(row["competitor_price"]) if "competitor_price" in raw_df.columns and pd.notna(row["competitor_price"]) else None
            )
            valid_records.append(record.model_dump())
        except (ValidationError, ValueError):
            continue

    master_df = pd.DataFrame(valid_records)
    if master_df.empty:
        return None, None, "No valid records found after validation."

    executive_summaries = []
    sku_simulations = {}

    for sku in master_df["sku"].unique():
        df = master_df[master_df["sku"] == sku].copy()
        if filter_outliers:
            df = remove_outliers(df, "units_sold")

        if len(df) < 4:
            continue

        df["ln_price"] = np.log(df["unit_price"])
        df["ln_demand"] = np.log(df["units_sold"])
        features = ["ln_price"]

        has_ad = df["ad_spend"].notna().all() and (df["ad_spend"] > 0).all() and df["ad_spend"].nunique() > 1
        has_comp = df["competitor_price"].notna().all() and df["competitor_price"].nunique() > 1

        if has_ad:
            df["ln_ad_spend"] = np.log(df["ad_spend"])
            features.append("ln_ad_spend")
        if has_comp:
            df["ln_comp_price"] = np.log(df["competitor_price"])
            features.append("ln_comp_price")

        X = sm.add_constant(df[features])
        y = df["ln_demand"]
        model = sm.OLS(y, X).fit()

        elasticity = model.params["ln_price"]
        p_value = model.pvalues["ln_price"]
        r_squared = model.rsquared
        cross_elasticity = model.params["ln_comp_price"] if has_comp else np.nan
        ad_elasticity = model.params["ln_ad_spend"] if has_ad else np.nan

        base_log_demand = model.params["const"]
        if has_ad:
            base_log_demand += ad_elasticity * df["ln_ad_spend"].mean()
        if has_comp:
            base_log_demand += cross_elasticity * df["ln_comp_price"].mean()

        avg_unit_cost = df["unit_cost"].mean()
        current_avg_price = df["unit_price"].mean()

        baseline_demand = np.exp(base_log_demand + elasticity * np.log(current_avg_price))
        baseline_profit = (current_avg_price - avg_unit_cost) * baseline_demand

        cost_floor = avg_unit_cost * (1 + min_margin_pct)
        guardrail_min_price = max(cost_floor, current_avg_price * (1 - max_price_change_pct))
        guardrail_max_price = max(guardrail_min_price * 1.01, current_avg_price * (1 + max_price_change_pct))

        sim_min = min(cost_floor, guardrail_min_price * 0.85)
        sim_max = max(df["unit_price"].max() * 1.5, guardrail_max_price * 1.15)
        test_prices = np.linspace(sim_min, sim_max, 500)

        predicted_demand = np.exp(base_log_demand + elasticity * np.log(test_prices))
        predicted_revenue = test_prices * predicted_demand
        predicted_profit = (test_prices - avg_unit_cost) * predicted_demand

        unconstrained_idx = np.argmax(predicted_profit)
        unconstrained_opt_price = test_prices[unconstrained_idx]

        guardrail_mask = (test_prices >= guardrail_min_price) & (test_prices <= guardrail_max_price)
        valid_prices = test_prices[guardrail_mask]
        valid_profits = predicted_profit[guardrail_mask]
        valid_demands = predicted_demand[guardrail_mask]

        best_guarded_idx = np.argmax(valid_profits)
        optimal_price = valid_prices[best_guarded_idx]
        max_profit = valid_profits[best_guarded_idx]
        expected_units = valid_demands[best_guarded_idx]

        price_change_pct = ((optimal_price - current_avg_price) / current_avg_price) * 100
        profit_lift = ((max_profit - baseline_profit) / abs(baseline_profit)) * 100
        guardrail_hit = abs(unconstrained_opt_price - optimal_price) > 0.05

        status_flag = "OK"
        if elasticity >= 0:
            status_flag = "WARNING: Positive PED"
        elif p_value > 0.05:
            status_flag = "WARNING: Low Significance"

        executive_summaries.append({
            "SKU": sku,
            "Price_Elasticity (PED)": round(elasticity, 4),
            "P_Value": round(p_value, 5),
            "R_Squared": round(r_squared, 4),
            "Unit_Cost ($)": round(avg_unit_cost, 2),
            "Current_Avg_Price ($)": round(current_avg_price, 2),
            "Guardrail_Min ($)": round(guardrail_min_price, 2),
            "Guardrail_Max ($)": round(guardrail_max_price, 2),
            "Unconstrained_Opt_Price ($)": round(unconstrained_opt_price, 2),
            "Recommended_Price ($)": round(optimal_price, 2),
            "Price_Change (%)": round(price_change_pct, 2),
            "Guardrail_Capped": "YES" if guardrail_hit else "NO",
            "Expected_Units": int(expected_units),
            "Baseline_Profit ($)": round(baseline_profit, 2),
            "Projected_Profit ($)": round(max_profit, 2),
            "Profit_Lift (%)": round(profit_lift, 2),
            "Model_Status": status_flag
        })

        sku_simulations[sku] = pd.DataFrame({
            "Simulated_Price ($)": np.round(test_prices, 2),
            "Within_Guardrail": ["YES" if (p >= guardrail_min_price and p <= guardrail_max_price) else "NO" for p in test_prices],
            "Predicted_Demand (Units)": np.round(predicted_demand, 0),
            "Projected_Revenue ($)": np.round(predicted_revenue, 2),
            "Projected_Profit ($)": np.round(predicted_profit, 2)
        })

    if not executive_summaries:
        return None, None, "Could not fit valid econometric models for any SKU."

    return pd.DataFrame(executive_summaries), sku_simulations, None

# --- STREAMLIT UI ---
st.title("🛡️ Enterprise Price Elasticity & Profit Optimizer (v3.1)")
st.markdown("Econometric log-linear demand modeling with configurable business **Price Guardrails**.")

# Sidebar Controls
st.sidebar.header("⚙️ Model & Guardrail Settings")
max_price_change = st.sidebar.slider("Max Allowed Price Change (±%)", min_value=5, max_value=50, value=20, step=5) / 100.0
min_margin = st.sidebar.slider("Minimum Profit Margin Over Cost (%)", min_value=0, max_value=50, value=10, step=5) / 100.0
filter_outliers = st.sidebar.checkbox("Filter Demand Outliers (IQR Method)", value=True)

st.sidebar.markdown("---")
st.sidebar.header("📂 Data Input")
uploaded_file = st.sidebar.file_uploader("Upload Sales Excel (.xlsx)", type=["xlsx"])
use_demo_data = st.sidebar.checkbox("Use Built-in Demo Dataset", value=True if uploaded_file is None else False)

if uploaded_file is not None:
    raw_df = pd.read_excel(uploaded_file)
elif use_demo_data:
    raw_df = generate_sample_data()
else:
    st.info("Please upload an Excel (.xlsx) file from the sidebar or enable the Demo Dataset.")
    st.stop()

summary_df, sku_simulations, error_msg = run_elasticity_model(raw_df, filter_outliers, max_price_change, min_margin)

if error_msg:
    st.error(error_msg)
    st.stop()

# KPI Metrics Row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Products (SKUs)", len(summary_df))
col2.metric("Avg Projected Profit Lift", f"{summary_df['Profit_Lift (%)'].mean():+.2f}%")
col3.metric("Guardrail-Capped SKUs", f"{(summary_df['Guardrail_Capped'] == 'YES').sum()} / {len(summary_df)}")
total_baseline = summary_df["Baseline_Profit ($)"].sum()
total_projected = summary_df["Projected_Profit ($)"].sum()
total_lift_pct = ((total_projected - total_baseline) / abs(total_baseline)) * 100
col4.metric("Portfolio Profit Gain", f"${total_projected - total_baseline:,.2f}", f"{total_lift_pct:+.2f}%")

st.markdown("---")
st.subheader("📊 Portfolio Executive Summary")
st.dataframe(summary_df, use_container_width=True)

# Interactive SKU Curve Explorer
st.markdown("---")
st.subheader("📈 SKU Profit & Demand Curve Simulation")
selected_sku = st.selectbox("Select Product (SKU) to Inspect:", summary_df["SKU"].tolist())

matched_rows = summary_df[summary_df["SKU"] == selected_sku]
if matched_rows.empty:
    st.warning(f"No summary data found for SKU: {selected_sku}")
    st.stop()

sku_row = matched_rows.iloc[0]
sim_df = sku_simulations[selected_sku]

# Guardrail Min ও Max নিরাপদে বের করা
if "Guardrail_Min ($)" in sku_row.index and "Guardrail_Max ($)" in sku_row.index:
    guardrail_min = float(sku_row["Guardrail_Min ($)"])
    guardrail_max = float(sku_row["Guardrail_Max ($)"])
elif "Allowed_Price_Range ($)" in sku_row.index:
    range_parts = str(sku_row["Allowed_Price_Range ($)"]).replace("$", "").split("-")
    guardrail_min = float(range_parts[0].strip())
    guardrail_max = float(range_parts[1].strip())
else:
    guardrail_min, guardrail_max = None, None

c1, c2 = st.columns([2, 1])

with c1:
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.set_xlabel("Simulated Unit Price ($)")
    ax1.set_ylabel("Projected Profit ($)", color="tab:green")
    ax1.plot(
        sim_df["Simulated_Price ($)"],
        sim_df["Projected_Profit ($)"],
        color="tab:green",
        linewidth=2.5,
        label="Projected Profit",
    )

    # Guardrail Shading
    if guardrail_min is not None and guardrail_max is not None:
        ax1.axvspan(
            guardrail_min,
            guardrail_max,
            color="green",
            alpha=0.1,
            label="Allowed Guardrail Zone",
        )

    ax1.axvline(
        float(sku_row["Current_Avg_Price ($)"]),
        color="gray",
        linestyle=":",
        linewidth=1.5,
        label=f"Current Price (${float(sku_row['Current_Avg_Price ($)']):.2f})",
    )
    ax1.axvline(
        float(sku_row["Recommended_Price ($)"]),
        color="blue",
        linestyle="--",
        linewidth=2,
        label=f"Recommended (${float(sku_row['Recommended_Price ($)']):.2f})",
    )
    ax1.tick_params(axis="y", labelcolor="tab:green")

    ax2 = ax1.twinx()
    ax2.set_ylabel("Predicted Demand (Units)", color="tab:orange")
    ax2.plot(
        sim_df["Simulated_Price ($)"],
        sim_df["Predicted_Demand (Units)"],
        color="tab:orange",
        linestyle="-.",
        linewidth=1.8,
        label="Predicted Demand",
    )
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
    plt.title(f"{selected_sku}: Profit & Demand Optimization Curve")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)    
  with c2:
    st.markdown(f"### `{selected_sku}` Insights")
    st.write(f"**Price Elasticity (PED):** `{sku_row['Price_Elasticity (PED)']}`")
    st.write(f"**R-Squared Fit:** `{sku_row['R_Squared']}` (P-val: `{sku_row['P_Value']}`)")
    st.write(f"**Current Avg Price:** `${sku_row['Current_Avg_Price ($)']:.2f}`")
    st.write(f"**Recommended Price:** `${sku_row['Recommended_Price ($)']:.2f}` (`{sku_row['Price_Change (%)']:+.2f}%`)")
    st.write(f"**Allowed Guardrail:** `${sku_row['Guardrail_Min ($)']:.2f}` – `${sku_row['Guardrail_Max ($)']:.2f}`")
    st.write(f"**Expected Sales Volume:** `{sku_row['Expected_Units']}` units")
    st.write(f"**Projected Profit Lift:** `{sku_row['Profit_Lift (%)']:+.2f}%`")

# Excel Export Button
output_buffer = io.BytesIO()
with pd.ExcelWriter(output_buffer, engine="openpyxl") as writer:
    summary_df.to_excel(writer, sheet_name="Portfolio_Summary", index=False)
    for sku, s_df in sku_simulations.items():
        s_df.to_excel(writer, sheet_name=f"Sim_{str(sku)[:25]}", index=False)

st.sidebar.markdown("---")
st.sidebar.download_button(
    label="📥 Download Full Excel Report",
    data=output_buffer.getvalue(),
    file_name="v3_1_streamlit_pricing_report.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)
