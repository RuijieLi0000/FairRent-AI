# FairRent-AI

**CS 441 Final Project (Fall 2026) — Rental Deal Detection and 2027–2028 Price Forecasting**  
**Author:** Ruijie Li (`ruijiel4`)

## Overview
FairRent AI is a two-stage machine learning system designed to estimate objective 2026 fair monthly rents for apartments in **New York City**, **Los Angeles**, and **Chicago**, classify listings as **Underpriced**, **Fair**, or **Overpriced**, and forecast expected rents for **2027 and 2028**.

To bridge the seven-year temporal domain shift between publicly available 2019 apartment datasets and live 2026 rental markets without massive re-annotation costs, FairRent AI decouples structural property valuation from macroeconomic rent inflation:
1. **Property Inputs ($x$):** 11 objective physical, location, and amenity features (`bedrooms`, `bathrooms`, `square_feet`, `dist_to_cbd_km`, city one-hot indicators, `parking`, `pets`, `laundry`, `luxury`), remaining completely blind to the landlord's asking price.
2. **ML Valuation Model:** A Histogram-Based Gradient Boosted Decision Tree (`HistGradientBoostingRegressor`) trained on 2019 cross-sectional listings to predict baseline 2019 monthly rent ($\hat{y}_{2019}$).
3. **Macro ZORI Calibration:** Multiplies $\hat{y}_{2019}$ by city-specific 2019-to-2026 inflation multipliers derived from Zillow's Observed Rent Index (ZORI): **1.39x** (NYC), **1.25x** (LA), and **1.39x** (Chicago).
4. **System Outputs:** Computes percentage markup vs. $\hat{y}_{2026}$ using a $\pm 12\%$ threshold (`Underpriced` $\le -12\%$, `Fair` within $\pm 12\%$, `Overpriced` $\ge +12\%$) and compounds city-level 2019–2026 CAGRs (NYC: `4.80%`, LA: `3.24%`, Chicago: `4.83%`) to forecast 2027 and 2028 rents.

## Key Experimental Results (Live 2026 Zillow Test Set, $N = 150$)

| Model | Test MAE (\$) | 95% Bootstrap CI (\$) | Wilcoxon $p$-value vs. Best |
| :--- | :---: | :---: | :---: |
| 1. Ridge Linear Baseline + ZORI | \$1,183.21 | [\$922.8, \$1,532.2] | $0.2146$ (Not Significant) |
| **2. Tabular GBDT + ZORI (Proposed)** | **\$1,165.99** | **[\$877.2, \$1,571.3]** | **Reference (Best)** |
| 3. Multimodal GBDT (Tabular + TF-IDF) + ZORI | \$1,462.49 | [\$1,147.6, \$1,907.9] | \$1.47 \times 10^{-7}$ (Significant) |

* **Physical features generalize across years:** Tabular GBDT + ZORI achieved the lowest Test MAE (**\$1,165.99**), capturing non-linear interactions between unit size and proximity to downtown.
* **Text descriptions suffer from vocabulary drift:** Adding TF-IDF features from listing descriptions significantly increased MAE to **\$1,462.49** ($p = 1.47 \times 10^{-7}$) due to shifting landlord marketing buzzwords between 2019 and 2026.

## Repository Structure
* `data_cleaning.ipynb` — End-to-end data preprocessing, feature engineering, ZORI calibration, model training, statistical testing, and visualization pipeline.
* `clean_train.csv` & `clean_val.csv` — Cleaned 2019 training and validation splits for NYC, LA, and Chicago.
* `rent.csv` — Zillow Observed Rent Index (ZORI) monthly time series (Jan 2015 – Oct 2026).
* `Zillow.csv` & `Zillow.xlsx` — Custom-curated out-of-time evaluation set of live Fall 2026 Zillow listings ($N = 152$ total across NYC, LA, and Chicago).
* `fig1_metro_overall_forecast_and_deals.png` & `fig2_unit_tier_forecast_and_deals.png` — Regional and unit-tier rent forecast and deal classification visualizations.

## Dataset Documentation (Data Card)
1. **Historical 2019 Listings (`clean_train.csv`, `clean_val.csv`):** Derived from the *Apartment for Rent Classified* dataset ([UCI Machine Learning Repository / Kaggle](https://archive.ics.uci.edu/dataset/555/apartment+for+rent+classified)), filtered to NYC, Los Angeles, and Chicago.
2. **Macroeconomic Rent Index (`rent.csv`):** Official seasonally adjusted monthly ZORI data from [Zillow Research](https://www.zillow.com/research/data/) (2015–2026).
3. **Custom 2026 Zillow Test Set (`Zillow.csv`, `Zillow.xlsx`):** Manually collected and verified in Fall 2026 from live Zillow rental listings across NYC (50), LA (50), and Chicago (52), spanning Studios, 1B, 2B, and 3B+
