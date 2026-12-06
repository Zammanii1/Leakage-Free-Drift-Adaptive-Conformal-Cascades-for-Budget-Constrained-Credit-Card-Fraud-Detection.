"""Generate Dataset C: simulated card transactions with a known concept drift.

Adapted from the transaction simulator of the Fraud Detection Handbook
(Le Borgne, Siblini, Lebichot & Bontempi, 2022), Chapter 3, Section 2:
https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html
Original code: https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook
(GNU GPL v3, so this derived script is distributed under GPL v3 as well.)

What is changed from the Handbook code
--------------------------------------
1. Customer, terminal and transaction generation follow the Handbook exactly.
2. The three fraud scenarios follow the Handbook, except that their parameters
   change at DRIFT_DAY (see settings.yaml -> dataset_c):
      S1  amount threshold       220 -> 150   (transactions on day >= DRIFT_DAY)
      S2  terminals compromised  2   -> 6     per day (windows starting on day >= DRIFT_DAY)
      S3  customers compromised  3   -> 9     per day (windows starting on day >= DRIFT_DAY)
   The compromise windows of S2 (28 days) and S3 (14 days) that start before
   DRIFT_DAY still run with the old settings, so the S2/S3 part of the drift
   builds up gradually after DRIFT_DAY. S1 changes immediately.
3. Pandas-3 compatible (no groupby.apply), fixed seeds, and a drift-free
   option (--no-drift) for checking.

Usage
-----
    python scripts/generate_dataset_c.py                 # writes data/raw/simulated_drift.csv
    python scripts/generate_dataset_c.py --no-drift      # control dataset, not used for results
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_settings  # noqa: E402


# ---------------------------------------------------------------- profiles
def generate_customer_profiles_table(n_customers, random_state=0):
    np.random.seed(random_state)
    rows = []
    for customer_id in range(n_customers):
        x = np.random.uniform(0, 100)
        y = np.random.uniform(0, 100)
        mean_amount = np.random.uniform(5, 100)
        std_amount = mean_amount / 2
        mean_nb_tx_per_day = np.random.uniform(0, 4)
        rows.append([customer_id, x, y, mean_amount, std_amount, mean_nb_tx_per_day])
    return pd.DataFrame(rows, columns=["CUSTOMER_ID", "x_customer_id", "y_customer_id",
                                       "mean_amount", "std_amount", "mean_nb_tx_per_day"])


def generate_terminal_profiles_table(n_terminals, random_state=0):
    np.random.seed(random_state)
    rows = []
    for terminal_id in range(n_terminals):
        rows.append([terminal_id, np.random.uniform(0, 100), np.random.uniform(0, 100)])
    return pd.DataFrame(rows, columns=["TERMINAL_ID", "x_terminal_id", "y_terminal_id"])


def get_list_terminals_within_radius(customer_row, x_y_terminals, r):
    x_y_customer = np.array([customer_row["x_customer_id"], customer_row["y_customer_id"]], dtype=float)
    dist = np.sqrt(np.sum(np.square(x_y_customer - x_y_terminals), axis=1))
    return list(np.where(dist < r)[0])


# ------------------------------------------------------------ transactions
def generate_transactions_table(customer_profile, start_date, nb_days):
    """Handbook logic, one customer. Seeds depend only on CUSTOMER_ID."""
    customer_transactions = []
    cid = int(customer_profile["CUSTOMER_ID"])
    random.seed(cid)
    np.random.seed(cid)
    terminals = customer_profile["available_terminals"]
    for day in range(nb_days):
        nb_tx = np.random.poisson(customer_profile["mean_nb_tx_per_day"])
        for _ in range(nb_tx):
            time_tx = int(np.random.normal(86400 / 2, 20000))
            if 0 < time_tx < 86400:
                amount = np.random.normal(customer_profile["mean_amount"], customer_profile["std_amount"])
                if amount < 0:
                    amount = np.random.uniform(0, customer_profile["mean_amount"] * 2)
                amount = np.round(amount, decimals=2)
                if len(terminals) > 0:
                    terminal_id = random.choice(terminals)
                    customer_transactions.append([time_tx + day * 86400, day, cid, terminal_id, amount])
    df = pd.DataFrame(customer_transactions,
                      columns=["TX_TIME_SECONDS", "TX_TIME_DAYS", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT"])
    if len(df) > 0:
        df["TX_DATETIME"] = pd.to_datetime(df["TX_TIME_SECONDS"], unit="s", origin=start_date)
        df = df[["TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT", "TX_TIME_SECONDS", "TX_TIME_DAYS"]]
    return df


def generate_dataset(n_customers, n_terminals, nb_days, start_date, r):
    t = time.time()
    customers = generate_customer_profiles_table(n_customers, random_state=0)
    terminals = generate_terminal_profiles_table(n_terminals, random_state=1)
    x_y_terminals = terminals[["x_terminal_id", "y_terminal_id"]].values.astype(float)
    customers["available_terminals"] = customers.apply(
        lambda row: get_list_terminals_within_radius(row, x_y_terminals, r), axis=1)
    print(f"profiles and terminal association: {time.time() - t:.1f}s", flush=True)

    t = time.time()
    frames = []
    for i, (_, row) in enumerate(customers.iterrows()):
        frames.append(generate_transactions_table(row, start_date, nb_days))
        if (i + 1) % 1000 == 0:
            print(f"  customers done: {i + 1}/{n_customers}", flush=True)
    tx = pd.concat([f for f in frames if len(f) > 0], ignore_index=True)
    # Same ordering as the Handbook: chronological, then renumber.
    tx = tx.sort_values("TX_DATETIME", kind="mergesort").reset_index(drop=True)
    tx.insert(0, "TRANSACTION_ID", np.arange(len(tx)))
    print(f"transactions: {time.time() - t:.1f}s, {len(tx):,} rows", flush=True)
    return customers, terminals, tx


# ------------------------------------------------------------------ frauds
def add_frauds(customers, terminals, tx, p_old, p_new, drift_day):
    """Handbook fraud scenarios with parameters that change at drift_day.

    p_old / p_new are dicts with keys: amount_threshold, n_terminals_per_day,
    n_customers_per_day. Passing drift_day=None applies p_old everywhere.
    """
    tx["TX_FRAUD"] = 0
    tx["TX_FRAUD_SCENARIO"] = 0
    days = tx["TX_TIME_DAYS"].to_numpy()

    def params_for(day):
        return p_new if (drift_day is not None and day >= drift_day) else p_old

    # Scenario 1: amount threshold (applies to the day of the transaction itself)
    thr = np.where(days >= drift_day, p_new["amount_threshold"], p_old["amount_threshold"]) \
        if drift_day is not None else np.full(len(tx), p_old["amount_threshold"])
    s1 = tx["TX_AMOUNT"].to_numpy() > thr
    tx.loc[s1, "TX_FRAUD"] = 1
    tx.loc[s1, "TX_FRAUD_SCENARIO"] = 1
    n1 = int(tx["TX_FRAUD"].sum())

    terminal_ids = tx["TERMINAL_ID"].to_numpy()
    customer_ids = tx["CUSTOMER_ID"].to_numpy()
    max_day = int(tx["TX_TIME_DAYS"].max())

    # Scenario 2: compromised terminals, 28-day windows
    fraud = tx["TX_FRAUD"].to_numpy().copy()
    scen = tx["TX_FRAUD_SCENARIO"].to_numpy().copy()
    for day in range(max_day):
        n_term = params_for(day)["n_terminals_per_day"]
        compromised = terminals["TERMINAL_ID"].sample(n=n_term, random_state=day).to_numpy()
        m = (days >= day) & (days < day + 28) & np.isin(terminal_ids, compromised)
        fraud[m] = 1
        scen[m] = 2
    n2 = int(fraud.sum()) - n1

    # Scenario 3: compromised customers, 14-day windows, a third of their
    # transactions get a 5x amount (as in the Handbook)
    amount = tx["TX_AMOUNT"].to_numpy().copy()
    for day in range(max_day):
        n_cust = params_for(day)["n_customers_per_day"]
        compromised = customers["CUSTOMER_ID"].sample(n=n_cust, random_state=day).to_numpy()
        idx = np.where((days >= day) & (days < day + 14) & np.isin(customer_ids, compromised))[0]
        random.seed(day)
        chosen = random.sample(list(idx), k=int(len(idx) / 3))
        amount[chosen] = amount[chosen] * 5
        fraud[chosen] = 1
        scen[chosen] = 3
    n3 = int(fraud.sum()) - n2 - n1

    tx["TX_AMOUNT"] = amount
    tx["TX_FRAUD"] = fraud
    tx["TX_FRAUD_SCENARIO"] = scen
    print(f"frauds by scenario (before overwrite by later scenarios): S1={n1:,} S2={n2:,} S3={n3:,}", flush=True)
    return tx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-drift", action="store_true", help="control run without drift (not used for results)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_settings()["dataset_c"]
    out = Path(args.out) if args.out else ROOT / "data" / "raw" / (
        "simulated_nodrift_control.csv" if args.no_drift else "simulated_drift.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    customers, terminals, tx = generate_dataset(
        cfg["n_customers"], cfg["n_terminals"], cfg["n_days"], cfg["start_date"], cfg["terminal_radius"])
    tx = add_frauds(customers, terminals, tx, cfg["fraud_params_before"], cfg["fraud_params_after"],
                    None if args.no_drift else cfg["drift_day"])

    cols = ["TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT",
            "TX_TIME_SECONDS", "TX_TIME_DAYS", "TX_FRAUD", "TX_FRAUD_SCENARIO"]
    tx[cols].to_csv(out, index=False)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    meta = {"file": str(out.relative_to(ROOT)), "rows": int(len(tx)), "frauds": int(tx["TX_FRAUD"].sum()),
            "sha256": digest, "no_drift_control": bool(args.no_drift)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
