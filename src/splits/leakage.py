"""Four-condition leakage check (methodology Objective 2 / Stage 1).

A protocol is leakage-free only if ALL four hold:
  (a) no row appears in more than one of train / calibration / test (by original row id);
  (b) no synthetic or resampled row is present in the test (or calibration) set;
  (c) the latest time in train is strictly earlier than the earliest time in calibration,
      and the latest time in calibration is strictly earlier than the earliest time in test
      (calibration is skipped when there is none);
  (d) the test fraud rate is close to the original dataset fraud rate. "Close" is made
      operational in settings.yaml: ratio test_rate / original_rate within [0.2, 5.0].
"""
import numpy as np


def leakage_check(*, train_ids, test_ids, time, y, original_fraud_rate, is_synthetic,
                  cal_ids=None, ratio_bounds=(0.2, 5.0)):
    """All arguments are numpy arrays indexed by row position in the evaluated table.

    train_ids/cal_ids/test_ids : row positions of each part
    time          : time value of each row (for synthetic rows, the interpolated value)
    y             : label of each row
    is_synthetic  : True for rows created by resampling (SMOTE etc.)
    original_fraud_rate : fraud rate of the original, untouched dataset
    """
    parts = {"train": np.asarray(train_ids), "test": np.asarray(test_ids)}
    if cal_ids is not None:
        parts["cal"] = np.asarray(cal_ids)

    # (a) overlap
    overlap = 0
    names = list(parts)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap += len(np.intersect1d(parts[names[i]], parts[names[j]]))
    a_ok = overlap == 0

    # (b) synthetic rows in test or calibration
    syn_test = int(is_synthetic[parts["test"]].sum())
    syn_cal = int(is_synthetic[parts["cal"]].sum()) if "cal" in parts else 0
    b_ok = (syn_test + syn_cal) == 0

    # (c) strict time order
    t = np.asarray(time)
    order = [k for k in ("train", "cal", "test") if k in parts]
    c_ok = all(t[parts[order[k]]].max() < t[parts[order[k + 1]]].min() for k in range(len(order) - 1))

    # (d) fraud rate
    test_rate = float(np.asarray(y)[parts["test"]].mean())
    ratio = test_rate / original_fraud_rate
    d_ok = ratio_bounds[0] <= ratio <= ratio_bounds[1]

    return {
        "a_no_overlap": a_ok, "overlap_rows": int(overlap),
        "b_no_synthetic_in_test": b_ok, "synthetic_in_test": syn_test, "synthetic_in_cal": syn_cal,
        "c_time_order": bool(c_ok),
        "d_fraud_rate_ok": bool(d_ok), "test_fraud_rate": test_rate, "test_to_original_rate_ratio": ratio,
        "n_train": len(parts["train"]), "n_test": len(parts["test"]),
        "n_test_fraud": int(np.asarray(y)[parts["test"]].sum()),
        "n_test_legit": int((np.asarray(y)[parts["test"]] == 0).sum()),
        "leakage_free": bool(a_ok and b_ok and c_ok and d_ok),
    }
