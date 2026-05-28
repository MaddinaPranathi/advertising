# Advertising Sales Forecasting

This repository performs sales forecasting using advertising spend data.

## Contents

- `Advertising.csv`: raw data input
- `sales_forecasting.py`: data preparation, model training, and output generation
- `requirements.txt`: Python dependencies
- `outputs/`: generated charts and forecast results

## Setup

1. Create a virtual environment
2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python sales_forecasting.py
```

## Generated Outputs

- `outputs/correlation_matrix.png`
- `outputs/predicted_vs_actual.png`
- `outputs/feature_importance.png`
- `outputs/advertising_impact_simulation.png`
- `outputs/forecast_results.csv`
- `outputs/model_summary.csv`

## Summary

The script cleans the data, derives platform and segment features from advertising spend, trains a regression model, and saves visualizations showing the relationships between advertising investment and sales outcomes. Use these results to guide advertising allocation and marketing strategy decisions.
