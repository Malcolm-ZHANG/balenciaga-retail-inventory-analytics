# Luxury retail inventory and demand analytics

This repository is a portfolio version of a capstone project on stock distribution and demand planning for a global luxury retail network. The project analyzes sales, stock, product, store, and order data to support inventory balancing decisions across regions, stores, product departments, and customer segments.

The original raw data is not included in this repository. The notebooks keep the analysis workflow and selected result artifacts so reviewers can understand the modeling approach without accessing the private source tables.

## Report and slides

- [Full report](report/final_report.pdf)
- [Presentation slides](slides/presentation.pdf)

## Project scope

The project combines business analysis and machine learning around three questions:

- How can stores be grouped by demand, stock behavior, and product mix?
- How do customer clusters and store clusters interact with sell-through performance?
- How well can daily demand be forecast at department, region, continent, and store level?

## Methods

- Store clustering with engineered demand and inventory features
- Customer clustering and sales mix analysis
- Sell-through allocation analysis against initial buy volumes
- Demand forecasting with recurrent neural networks
- Baseline forecasting with SARIMA
- Forecast evaluation with mean absolute error

## Result examples

The report and notebooks include selected forecast outputs and cluster analysis summaries. A few forecast examples are shown below.

<img src="report/figures/RNN_MEN'S_SHOES_WW.png" alt="RNN forecast for men's shoes worldwide" width="720">

<img src="report/figures/ARIMA_MEN'S_SHOES_WW.png" alt="SARIMA forecast for men's shoes worldwide" width="720">

<img src="report/figures/RNN_WOMEN'S%20HANDBAGS_Continental_Europe.png" alt="RNN forecast for women's handbags in Continental Europe" width="720">

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── Supervised_Reinforcement.ipynb
├── Unsupervised.ipynb
├── utils.py
├── report
│   ├── final_report.pdf
│   └── figures
└── slides
    └── presentation.pdf
```

## Files

- `Unsupervised.ipynb`: store clustering, customer clustering, sell-through allocation, and cluster-level business views.
- `Supervised_Reinforcement.ipynb`: department-level forecasting with RNN and SARIMA models, store-level forecasting, and reinforcement learning experiments.
- `utils.py`: shared utilities for seasonal feature engineering, rolling neural-network forecasts, and forecast plotting.
- `report/final_report.pdf`: complete project report with methodology, results, appendices, and references.
- `slides/presentation.pdf`: final presentation deck used to summarize the project.

## Data

The analysis expects the following raw files in the project root when running the notebooks locally:

- `stock.csv`
- `sales.csv`
- `product.csv`
- `location.csv`
- `Order.xlsx`

These files are intentionally excluded from the repository. The `.gitignore` also excludes common tabular data, generated model files, notebook checkpoints, and Python cache files.

## Environment

The notebooks were developed with Python 3.11. Install the main dependencies with:

```bash
python -m pip install -r requirements.txt
```

Then open the notebooks with Jupyter:

```bash
jupyter notebook
```

The notebooks require the private source data files listed above to rerun from start to finish. Without those files, reviewers can still inspect the analysis code, report, and saved result figures.

## Notes for reviewers

This was a team capstone project. This repository is maintained as a portfolio copy focused on the analytical workflow, modeling choices, and presentation of results.
