import csv
import io
import math
import random

random.seed(42)


def _sigmoid(z):
  if z > 500:
    return 1.0
  if z + 500 > 0:
    return 1.0 / (1.0 + math.exp(-z))
  return 0.0


class PureLogisticModel:

  def __init__(self, n_features, lr=0.05, epochs=30):
    self.w = [0.0] * n_features
    self.b = 0.0
    self.lr = lr
    self.epochs = epochs
    self.means = [0.0] * n_features
    self.stds = [1.0] * n_features

  def fit(self, X, y):
    n, d = len(X), len(X[0])
    for j in range(d):
      col = [X[i][j] for i in range(n)]
      m = sum(col) / n
      v = sum((val - m) ** 2 for val in col) / n
      self.means[j] = m
      self.stds[j] = math.sqrt(v) + 1e-8

    Xs = [
        [(X[i][j] - self.means[j]) / self.stds[j] for j in range(d)]
        for i in range(n)
    ]
    for _ in range(self.epochs):
      for i in range(n):
        err = (
            _sigmoid(sum(self.w[j] * Xs[i][j] for j in range(d)) + self.b) - y[i]
        )
        for j in range(d):
          self.w[j] -= self.lr * err * Xs[i][j]
        self.b -= self.lr * err
    return self

  def predict_proba(self, X):
    d = len(self.w)
    return [
        _sigmoid(
            sum(
                self.w[j] * ((row[j] - self.means[j]) / self.stds[j])
                for j in range(d)
            )
            + self.b
        )
        for row in X
    ]

  def predict(self, X):
    return [1 if p >= 0.5 else 0 for p in self.predict_proba(X)]


def _compute_auc(pos_scores, neg_scores):
  if not pos_scores or not neg_scores:
    return 0.5
  wins = sum(
      1.0 if sp > sn else (0.5 if sp == sn else 0.0)
      for sp in pos_scores
      for sn in neg_scores
  )
  return wins / (len(pos_scores) * len(neg_scores))


def _compute_f1(y_true, y_pred):
  tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
  fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
  fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
  return (2 * tp) / (2 * tp + fp + fn + 1e-8)


def run_unlearning_pipeline(
    csv_text,
    label_col="Class",
    rule_col="Amount",
    rule_val=200.0,
    tau=3.0,
    sigma=0.05,
):
  reader = csv.DictReader(io.StringIO(csv_text))
  if not reader.fieldnames:
    return {"status": "error", "message": "Empty or invalid CSV input."}

  feature_cols = [c for c in reader.fieldnames if c != label_col]
  normal_rows, shared_frauds, novel_frauds = [], [], []

  for row in reader:
    try:
      vals = [float(row[c]) for c in feature_cols]
      label = int(float(row[label_col]))
      r_metric = float(row[rule_col])
    except (ValueError, KeyError):
      continue

    if label == 0:
      if len(normal_rows) == 3500:
        continue
      normal_rows.append(vals)
    else:
      if r_metric >= rule_val:
        novel_frauds.append(vals)
      else:
        shared_frauds.append(vals)

  if not novel_frauds or not normal_rows:
    return {
        "status": "error",
        "message": "No matching Pattern 11 or normal rows found.",
    }

  half = max(1, len(novel_frauds) // 2)
  X_norm = normal_rows[:2800]
  X_sh = shared_frauds[: max(1, int(len(shared_frauds) * 0.8))]
  X_p11_A = novel_frauds[:half]
  X_te_p11_B = novel_frauds[half:] if len(novel_frauds) > 1 else novel_frauds
  X_te_sh = normal_rows[2800:] + shared_frauds[int(len(shared_frauds) * 0.8) :]
  y_te_sh = [0] * len(normal_rows[2800:]) + [1] * len(
      shared_frauds[int(len(shared_frauds) * 0.8) :]
  )
  X_nonmem = normal_rows[: len(X_p11_A)]

  d = len(feature_cols)
  id_cols, sig_cols, pop_stats, audit_list = [], [], [], []

  for j, cname in enumerate(feature_cols):
    p_col = [r[j] for r in X_norm]
    u_col = [r[j] for r in X_p11_A]
    pm = sum(p_col) / len(p_col)
    ps = math.sqrt(sum((v - pm) ** 2 for v in p_col) / len(p_col))
    um = sum(u_col) / len(u_col)
    us = math.sqrt(sum((v - um) ** 2 for v in u_col) / len(u_col))
    pop_stats.append((pm, ps))
    rho = ps / (us + 1e-6)

    if rho > tau:
      id_cols.append(j)
      action = "FORGET"
    else:
      sig_cols.append(j)
      action = "RETAIN"

    audit_list.append(
        {"feature": cname, "rho": round(rho, 4), "action": action}
    )

  X_p11_san = []
  for row in X_p11_A:
    nr = list(row)
    for j in id_cols:
      nr[j] = random.gauss(pop_stats[j][0], pop_stats[j][1])
    for j in sig_cols:
      nr[j] = row[j] + random.gauss(0.0, sigma)
    X_p11_san.append(nr)

  metrics_list = []
  for method_name, X_tr, y_tr in [
      (
          "1. Original (No Unlearning)",
          X_norm + X_sh + X_p11_A,
          [0] * len(X_norm) + [1] * len(X_sh) + [1] * len(X_p11_A),
      ),
      (
          "2. Standard Full-Wipe Unlearning",
          X_norm + X_sh,
          [0] * len(X_norm) + [1] * len(X_sh),
      ),
      (
          "3. Proposed Signal-Preserving",
          X_norm + X_sh + X_p11_san,
          [0] * len(X_norm) + [1] * len(X_sh) + [1] * len(X_p11_A),
      ),
  ]:
    m = PureLogisticModel(d).fit(X_tr, y_tr)
    sh_f1 = _compute_f1(y_te_sh, m.predict(X_te_sh))
    att_r = sum(m.predict(X_te_p11_B)) / len(X_te_p11_B)
    p_auc = _compute_auc(m.predict_proba(X_p11_A), m.predict_proba(X_nonmem))
    metrics_list.append({
        "method": method_name,
        "shared_f1": round(sh_f1, 4),
        "p11_attack_recall": round(att_r, 4),
        "privacy_auc": round(p_auc, 4),
    })

  return {
      "status": "ok",
      "summary": {
          "forgotten_cols": len(id_cols),
          "retained_cols": len(sig_cols),
      },
      "audit": audit_list,
      "metrics": metrics_list,
  }
