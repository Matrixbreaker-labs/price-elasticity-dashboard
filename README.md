🛡️ Enterprise Price Elasticity & Profit Optimization Engine (v3.1)
An interactive, production-grade Econometric Pricing Engine & Streamlit Web Dashboard built to help e-commerce, retail, and B2B businesses calculate Price Elasticity of Demand (PED), simulate demand sensitivity, and identify profit-maximizing prices within safe business guardrails.
---
🚀 Key Features
Multi-SKU Portfolio Analysis: Automatically segments and models multiple products (`sku` / `product_id`) from a single Excel upload.
Multivariate Log-Linear Regression ($\ln Q = a + b \ln P$): Supports optional control variables like Marketing Spend (`ad_spend`) and Competitor Pricing (`competitor_price`) to isolate true price sensitivity and calculate Cross-Price Elasticity.
Configurable Business Guardrails:
Max Price Change Cap ($\pm%$): Prevents unrealistic price shocks (e.g., capping recommendations within $\pm 20%$ of current average price).
Minimum Profit Margin Floor ($%$): Ensures recommended prices never drop below a safe profit margin over unit cost.
Automated Outlier Filtering (IQR): Cleans anomalous bulk orders or data-entry errors prior to regression modeling.
Strict Schema Validation: Uses Pydantic to validate incoming Excel rows and prevent pipeline crashes on corrupt records.
Interactive Dashboard & Excel Export: Live Streamlit UI with interactive sliders, visual profit/demand curves, and one-click multi-sheet Excel report downloads.
---
📊 Input Excel Format
Upload any `.xlsx` file containing the following columns (case-insensitive):
Column Name	Required	Description
`unit_price`	Yes	Historical selling price per unit
`units_sold`	Yes	Quantity of units sold
`unit_cost`	Yes	Production or landed cost per unit
`sku` (or `product_id`)	No	Product identifier for multi-SKU portfolios
`ad_spend`	No	Advertising/marketing expenditure during the period
`competitor_price`	No	Competitor's price for the same/similar item
(Note: The web dashboard also includes a Built-in Demo Dataset mode so visitors can test the engine immediately without uploading a file.)
---
🛠️ Tech Stack
Frontend & Hosting: Streamlit, Streamlit Community Cloud
Econometrics & Statistics: Statsmodels (OLS), NumPy, Pandas
Data Validation: Pydantic
Visualization & Reporting: Matplotlib, OpenPyXL
---
💻 Quick Start (Local Installation)
Clone the repository:
```bash
   git clone https://github.com/your-username/price-elasticity-dashboard.git
   cd price-elasticity-dashboard
   ```
Install dependencies:
```bash
   pip install -r requirements.txt
   ```
Run the Streamlit dashboard:
```bash
   streamlit run app.py
   ```
---
📈 Business Impact & Use Cases
Margin Expansion: Identify inelastic products where modest price increases drive significant net profit lift without hurting volume.
Volume & Revenue Growth: Spot highly elastic products where targeted price reductions unlock disproportionate demand growth.
Risk-Controlled Execution: Bridge the gap between theoretical econometrics and real-world retail constraints using built-in price guardrails.
