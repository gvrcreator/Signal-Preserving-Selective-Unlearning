import math
import random

random.seed(42)

def sigmoid(z):
  if z > 500:
    return 1.0
  if z < -500:
    return 0.0
  return 1.0 / (1.0 + math.exp(-z))

def dot(a, b):
  return sum(x * y for x, y in zip(a, b))

class PureLogisticModel:

  def __init__(self, n_features, lr=0.1, epochs=40):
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
        err = sigmoid(dot(self.w, Xs[i]) + self.b) - y[i]
        for j in range(d):
          self.w[j] -= self.lr * err * Xs[i][j]
        self.b -= self.lr * err
    return self

  def predict_proba(self, X):
    d = len(self.w)
    return [
        sigmoid(
            dot(
                self.w,
                [(row[j] - self.means[j]) / self.stds[j] for j in range(d)],
            )
            + self.b
        )
        for row in X
    ]

  def predict(self, X):
    return [1 if p >= 0.5 else 0 for p in self.predict_proba(X)]

def compute_auc(pos_scores, neg_scores):
  wins = sum(
      1.0 if sp > sn else (0.5 if sp == sn else 0.0)
      for sp in pos_scores
      for sn in neg_scores
  )
  return wins / (len(pos_scores) * len(neg_scores))

def compute_f1(y_true, y_pred):
  tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
  fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
  fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
  return (2 * tp) / (2 * tp + fp + fn + 1e-8)

def run_domain_experiment(
    domain_name,
    sh_sig,
    p11_att_sig,
    p11_gro_sig,
    custA_id_loc,
    custB_id_loc,
    tau=3.0,
):
  # Shared Patterns (1-10)
  X_norm = [
      [random.gauss(50, 10) for _ in range(4)]
      + [random.gauss(0.2, 0.1) for _ in range(4)]
      for _ in range(1200)
  ]
  y_norm = [0] * 1200
  X_sh = [
      [random.gauss(52, 10) for _ in range(4)]
      + [s + random.gauss(0, 0.12) for s in sh_sig]
      for _ in range(200)
  ]
  y_sh = [1] * 200

  # Customer A Unique Pattern 11 (Attack + Growth)
  X_p11_att = [
      [random.gauss(custA_id_loc, 1.5) for _ in range(4)]
      + [s + random.gauss(0, 0.03) for s in p11_att_sig]
      for _ in range(25)
  ]
  X_p11_gro = [
      [random.gauss(custA_id_loc, 1.5) for _ in range(4)]
      + [s + random.gauss(0, 0.03) for s in p11_gro_sig]
      for _ in range(25)
  ]
  X_p11_all = X_p11_att + X_p11_gro
  y_p11_all = [1] * 25 + [0] * 25

  # Automatic Feature Bifurcation (rho_j)
  id_cols, sig_cols, pop_stats = [], [], []
  for j in range(8):
    p_col = [r[j] for r in X_norm]
    u_col = [r[j] for r in X_p11_all]
    pm = sum(p_col) / len(p_col)
    ps = math.sqrt(sum((v - pm) ** 2 for v in p_col) / len(p_col))
    um = sum(u_col) / len(u_col)
    us = math.sqrt(sum((v - um) ** 2 for v in u_col) / len(u_col))
    pop_stats.append((pm, ps))
    if (ps / (us + 1e-6)) > tau:
      id_cols.append(j)
    else:
      sig_cols.append(j)

  X_p11_san = []
  for row in X_p11_all:
    nr = list(row)
    for j in id_cols:
      nr[j] = random.gauss(pop_stats[j][0], pop_stats[j][1])
    for j in sig_cols:
      nr[j] = row[j] + random.gauss(0.0, 0.05)
    X_p11_san.append(nr)

  # Test Sets on Customer B
  X_te_sh = [
      [random.gauss(50, 10) for _ in range(4)]
      + [random.gauss(0.2, 0.1) for _ in range(4)]
      for _ in range(250)
  ] + [
      [random.gauss(52, 10) for _ in range(4)]
      + [s + random.gauss(0, 0.12) for s in sh_sig]
      for _ in range(50)
  ]
  y_te_sh = [0] * 250 + [1] * 50
  X_te_att = [
      [random.gauss(custB_id_loc, 5.0) for _ in range(4)]
      + [s + random.gauss(0, 0.04) for s in p11_att_sig]
      for _ in range(100)
  ]
  X_te_gro = [
      [random.gauss(custB_id_loc, 5.0) for _ in range(4)]
      + [s + random.gauss(0, 0.04) for s in p11_gro_sig]
      for _ in range(100)
  ]
  X_nonmem = [
      [random.gauss(50, 10) for _ in range(4)]
      + [random.gauss(0.2, 0.1) for _ in range(4)]
      for _ in range(50)
  ]

  print(f"\n=== {domain_name} ===")
  print(
      f"{'Method':32s} | {'Shared F1':9s} | {'P11 Attack':10s} |"
      f" {'P11 Growth':10s} | {'Privacy AUC':11s}"
  )
  print("-" * 84)
  for label, X_tr, y_tr in [
      (
          "1. Original (No Unlearning)",
          X_norm + X_sh + X_p11_all,
          y_norm + y_sh + y_p11_all,
      ),
      ("2. Standard Full-Wipe", X_norm + X_sh, y_norm + y_sh),
      (
          "3. Proposed Signal-Preserving",
          X_norm + X_sh + X_p11_san,
          y_norm + y_sh + y_p11_all,
      ),
  ]:
    m = PureLogisticModel(8).fit(X_tr, y_tr)
    sh_f1 = compute_f1(y_te_sh, m.predict(X_te_sh))
    att_r = sum(m.predict(X_te_att)) / len(X_te_att)
    gro_a = 1.0 - (sum(m.predict(X_te_gro)) / len(X_te_gro))
    p_auc = compute_auc(m.predict_proba(X_p11_all), m.predict_proba(X_nonmem))
    print(
        f"{label:32s} | {sh_f1:9.4f} | {att_r:10.4f} | {gro_a:10.4f} |"
        f" {p_auc:11.4f}"
    )

# Run across 3 distinct financial & cyber domains
run_domain_experiment(
    "DATASET A: Banking Wire & API Cyber-Fraud",
    sh_sig=[0.75, 0.70, 0.72, 0.74],
    p11_att_sig=[0.92, -0.85, 0.90, 0.88],
    p11_gro_sig=[-0.80, 0.85, 0.78, -0.75],
    custA_id_loc=95.0,
    custB_id_loc=30.0,
)

run_domain_experiment(
    "DATASET B: Credit Card POS Cloning vs. Holiday Travel",
    sh_sig=[0.68, 0.74, 0.71, 0.69],
    p11_att_sig=[0.95, 0.91, -0.88, 0.84],
    p11_gro_sig=[-0.72, 0.88, 0.82, -0.79],
    custA_id_loc=88.0,
    custB_id_loc=22.0,
)

run_domain_experiment(
    "DATASET C: Enterprise Treasury Breach vs. Quarter-End Audit",
    sh_sig=[0.72, 0.69, 0.76, 0.71],
    p11_att_sig=[-0.90, 0.94, 0.89, 0.91],
    p11_gro_sig=[0.79, -0.82, 0.85, 0.77],
    custA_id_loc=92.0,
    custB_id_loc=25.0,
)
