# Fraud Detection ML

Can a machine learning model catch more card fraud than simple risk rules at the same number of alerts, and what does it cost in false alarms?

This project extends [Fraud Risk Analytics](https://github.com/vineetpandey007/Fraud-Risk-Analytics), where rule-based flags were the benchmark.

> All data in this project is **simulated**. The results do not describe real cardholders or merchants, and real fraud is likely to be harder to detect.

![Precision-recall curves](pr_curve.png)

## Data and tools

- **Data:** `fraudTrain.csv` from the [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) on Kaggle
- **Size:** 1,296,675 transactions, January 2019 to June 2020, with a 0.58% fraud rate
- **Tools:** PySpark ML (Google Colab), pandas, scikit-learn metrics, matplotlib

## Evaluation design

| Period | Use | Rows | Fraud rate |
|---|---|---|---|
| Jan to Sep 2019 | Training | 644,611 | 0.59% |
| Oct to Dec 2019 | Choosing the alert threshold | 280,239 | 0.51% |
| Jan to Jun 2020 | Final test, used once | 371,825 | 0.61% |

- The split is by time, not random, so the model is tested on transactions that come after its training data.
- Accuracy is not reported, because 99.4% of transactions are not fraud. The main metric is **PR-AUC**, with precision and recall at the chosen threshold.
- The threshold was chosen on the validation period only.
- **Cost assumption:** a missed fraud costs its amount, and each alert costs a $5 review fee. The fee is an assumption, not a measured value.

## Features

- Transaction: amount, log amount, hour, night flag (10 pm to 3:59 am), weekday, category
- Card behaviour: transactions in the previous 24 hours, amount compared with the card's earlier average, seconds since the card's previous transaction
- Customer and distance: age, city population, distance between cardholder and merchant

All card-level features use earlier transactions only, so no future information leaks into training. Names, addresses, card numbers and gender were excluded.

## Models

- **Logistic regression:** simple baseline
- **Gradient-boosted trees (GBT):** 50 iterations, depth 5
- Fraud rows were weighted 13 times higher than normal rows to handle the imbalance.

## Results (2020 test data)

![Frauds caught with about 6,000 alerts](alerts_comparison.png)

| | 3+ rules | Logistic regression | GBT |
|---|---|---|---|
| PR-AUC | n/a | 0.314 | **0.860** |
| Alerts raised | 6,063 | 2,749 | 1,871 |
| Frauds caught | 1,413 | 1,258 | 1,646 |
| Precision | 23.3% | 45.8% | **88.0%** |
| Recall | 61.8% | 55.0% | **72.0%** |
| Review fees plus missed fraud value | $264,360 | $238,128 | **$212,155** |

**Same alert volume:** using the top 6,075 scores, the GBT caught **2,124** of the 2,286 frauds, against 1,585 for logistic regression and 1,413 for the 3+ rules.

**Same recall:** at 61.8% recall, GBT precision is 94.8%, against 43.2% for logistic regression and 23.3% for the rules.

The GBT is about 20% cheaper than the rules on the assumed cost.

## What drives the model

![Top 10 features](feature_importance.png)

- Transaction amount is the strongest signal.
- Card behaviour features (amount compared with the card's average, time since the last transaction, recent transaction count) add substantial signal on top of amount.
- Distance to the merchant was not in the top 10.

## Where the model fails

Of the 2,286 test frauds, the GBT missed 640.

- **Small fraud is caught well in `gas_transport`** (98.3%), where fraud averages about $12 and amount rules cannot flag it.
- **Daytime fraud is harder:** 40.6% caught, against 77.5% at night. The $50 to $200 band had only 1.8% caught.
- **Rare categories drive the misses:** seven categories (`food_dining`, `grocery_net`, `health_fitness`, `kids_pets`, `misc_pos`, `personal_care` and `travel`) had 369 frauds with about 5% caught, and make up 55% of all misses. The model probably saw too few examples of them in training.

## Limitations

- The data is simulated, so patterns are cleaner than in real transactions.
- Models were trained once, with no hyperparameter search or repeated runs.
- The rule thresholds came from the earlier project, whose exploratory queries used both years. This favours the rules, so the model's advantage is not inflated by the test design.
- The $5 review fee is an assumption, and the results depend on it.
- This is a notebook analysis, not a production system. It has no monitoring, drift checks or fairness review.

## Files

- `Fraud_Detection_ML.ipynb`: feature engineering, training and evaluation
- `pr_curve.png`, `alerts_comparison.png`, `feature_importance.png`: charts
