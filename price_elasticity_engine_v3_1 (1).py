import os
import argparse
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from typing import Optional
from pydantic import BaseModel, Field, ValidationError

# 1. Flexible Enterprise Data Validation Schema (v3.1)
class SalesRecordSchemaV3(BaseModel):
    sku: str = Field(default="DEFAULT_PRODUCT")
    unit_price: float = Field(..., gt=0)
    units_sold: int = Field(..., gt=0)
    unit_cost: float = Field(..., gt=0)
    ad_spend: Optional[float] = Field(default=None, ge=0)
    competitor_price: Optional[float] = Field(default=None, gt=0)

# 2. Outlier Removal Helper (IQR Method)
def remove_outliers(df: pd.DataFrame, column: str) -> pd.DataFrame:
    if len(df) < 8:
        return df
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

# 3. Core Econometric & Guardrailed Optimization Engine (v3.1)
def run_dynamic_elasticity_pipeline_v3_1(
    input_filename: str = "sample_sales_data_v3.xlsx",
    filter_outliers: bool = True,
    max_price_change_pct: float = 0.20,
    min_margin_pct: float = 0.10
):
    print("=================================================================")
    print("INITIALIZING: ENTERPRISE PRICE ELASTICITY ENGINE (v3.1)")
    print(f"Guardrails Active: Max Price Change +/-{int(max_price_change_pct*100)}% | Min Margin {int(min_margin_pct*100)}%")
    print("=================================================================\n")

    if not os.path.exists(input_filename):
        print(f"[ERROR] File not found: {input_filename}")
        return

    base_name, _ = os.path.splitext(os.path.basename(input_filename))

    try:
        raw_df = pd.read_excel(input_filename)
        raw_df.columns = [str(col).strip().lower() for col in raw_df.columns]
    except Exception as e:
        print(f"[ERROR] Error reading Excel file: {e}")
        return

    if "product_id" in raw_df.columns and "sku" not in raw_df.columns:
        raw_df.rename(columns={"product_id": "sku"}, inplace=True)

    required_cols = {"unit_price", "units_sold", "unit_cost"}
    if not required_cols.issubset(set(raw_df.columns)):
        print(f"[ERROR] Missing required columns: {required_cols}")
        return

    valid_records = []
    for index, row in raw_df.iterrows():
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
            print(f"[WARNING] Skipping invalid row {index + 2}")

    master_df = pd.DataFrame(valid_records)
    if master_df.empty:
        print("[ERROR] No valid records found.")
        return

    skus = master_df["sku"].unique()
    print(f"[OK] Verified {len(master_df)} records across {len(skus)} product(s)/SKU(s).\n")

    executive_summaries = []
    sku_simulations = {}

    for sku in skus:
        df = master_df[master_df["sku"] == sku].copy()

        if filter_outliers:
            before_len = len(df)
            df = remove_outliers(df, "units_sold")
            if len(df) < before_len:
                print(f"[CLEAN] [{sku}] Filtered {before_len - len(df)} outlier row(s).")

        if len(df) < 4:
            print(f"[WARNING] [{sku}] Skipped: Insufficient data points ({len(df)} rows) for reliable regression.")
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
            "Allowed_Price_Range ($)": f"${guardrail_min_price:.2f} - ${guardrail_max_price:.2f}",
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
        print("[ERROR] Could not generate models for any SKU.")
        return

    summary_df = pd.DataFrame(executive_summaries)
    print("-----------------------------------------------------------------")
    print("GUARDRAILED PORTFOLIO EXECUTIVE SUMMARY (v3.1)")
    print("-----------------------------------------------------------------")
    display_cols = [
        "SKU", "Price_Elasticity (PED)", "Current_Avg_Price ($)",
        "Recommended_Price ($)", "Price_Change (%)", "Guardrail_Capped", "Profit_Lift (%)"
    ]
    print(summary_df[display_cols].to_string(index=False))

    chart_filename = f"v3_1_guardrailed_chart_{base_name}.png"
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(summary_df))
    width = 0.35

    ax.bar(x - width/2, summary_df["Current_Avg_Price ($)"], width, label="Current Avg Price ($)", color="#95a5a6")
    ax.bar(x + width/2, summary_df["Recommended_Price ($)"], width, label="Guardrailed Optimal Price ($)", color="#2980b9")

    ax.set_ylabel("Price ($)")
    ax.set_title(f"Current vs. Guardrailed Optimal Pricing (+/-{int(max_price_change_pct*100)}% Cap)")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["SKU"], rotation=25, ha="right")
    ax.legend()
    plt.tight_layout()
    plt.savefig(chart_filename, dpi=300)
    plt.close()

    output_file = f"v3_1_guardrailed_pricing_{base_name}.xlsx"
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Portfolio_Summary", index=False)
        for sku, sim_df in sku_simulations.items():
            safe_sheet_name = f"Sim_{str(sku)[:25]}"
            sim_df.to_excel(writer, sheet_name=safe_sheet_name, index=False)

    print(f"\n[SAVED] Enterprise v3.1 report exported: {output_file}")
    print(f"[SAVED] Comparison chart exported: {chart_filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Enterprise Price Elasticity Engine v3.1")
    parser.add_argument("--input", type=str, default="sample_sales_data_v3.xlsx", help="Path to input .xlsx file")
    parser.add_argument("--max-change", type=float, default=0.20, help="Max allowed price change fraction (e.g. 0.20)")
    parser.add_argument("--min-margin", type=float, default=0.10, help="Min profit margin fraction (e.g. 0.10)")
    parser.add_argument("--no-outlier-filter", action="store_true", help="Disable IQR outlier filtering")
    args = parser.parse_args()

    run_dynamic_elasticity_pipeline_v3_1(
        input_filename=args.input,
        filter_outliers=not args.no_outlier_filter,
        max_price_change_pct=args.max_change,
        min_margin_pct=args.min_margin
    )
