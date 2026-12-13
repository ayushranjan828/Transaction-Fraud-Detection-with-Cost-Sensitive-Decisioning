https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud


## Web app (API + dashboard)

```bash
cd Backend
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Open http://localhost:8000. API docs are at http://localhost:8000/docs.

| Tab | What it does |
|---|---|
| Analyzer | Enter a transaction, or use a sample, a random real transaction, or a pasted `creditcard.csv` row. Shows the verdict (genuine / suspicious / fraud), the action (APPROVE / REVIEW / BLOCK), the expected cost of each action, the probability zones for that amount, SHAP drivers and a policy map. |
| Dashboard | KPIs, decision mix, cost by strategy, ground-truth performance (catch rate, false declines, realized cost), distributions, top risk drivers, highest-risk alerts and a policy what-if tool. **Run replay** streams real labelled test-period transactions. |
| Transactions | Filter, sort and export to CSV; click a row to open it in the Analyzer. |
| Model & policy | How a decision is made, model details and the full policy map. |

Replay and random samples need `Dataset/creditcard.csv`. Costs are set with the `FP_COST`, `REVIEW_COST` and `USE_REVIEW` environment variables, and verdict bands with `FRAUD_PROB` and `SUSPICIOUS_PROB` (see `Backend/app/config.py`). Link to a scored transaction with `/?txn=<id>`.
