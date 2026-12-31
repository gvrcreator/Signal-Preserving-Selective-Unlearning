import csv
import math
import random

random.seed(42)

def sigmoid(z):
  if z > 500:
    return 1.0
  if z + 500 > 0:
    return 1.0 / (1.0 + math.exp(-z))
  return 0.0

def dot(a, b):
  return sum(x * y for x, y in zip(a, b))

class PureLogisticModel:

  def __init__(self, n_features, lr=0.05, epochs=35):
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

# 1. Load Real Kaggle creditcard.csv (Features V1..V28 + Amount)
normal_rows, fraud_rows = [], []
with open("creditcard.csv", "r") as f:
  reader = csv.reader(f)
  header = next(reader)
  for row in reader:
    vals = [float(x) for x in row[1:30]]
    label = int(float(row[30]))
    if label == 0:
      if len(normal_rows) == 4000:
        continue
      normal_rows.append(vals)
    else:
      fraud_rows.append(vals)

# 2. Separate Shared Frauds (Patterns 1-10) vs. Rare High-Value Novel Fraud (Pattern 11, Amount >= 200)
shared_frauds = [r for r in fraud_rows if not (r[28] >= 200.0)]
novel_frauds = [r for r in fraud_rows if r[28] >= 200.0]

half = len(novel_frauds) // 2
custA_novel = novel_frauds[:half]
custB_novel = novel_frauds[half:]

# Attach simulated Customer Identity metadata (Account_Token & Device_Hash)
# Population avg = 50 (std=10), Customer A unique ID = 99 (std=1.0), Customer B unique ID = 20 (std=5.0)
def add_identity(rows, id_mean, id_std):
  return [
      [random.gauss(id_mean, id_std), random.gauss(id_mean, id_std)] + r
      for r in rows
  ]

X_norm_all = add_identity(normal_rows, 50.0, 10.0)
X_sh_all = add_identity(shared_frauds, 50.0, 10.0)
X_p11_A = add_identity(custA_novel, 99.0, 1.0)
X_te_p11_B = add_identity(custB_novel, 20.0, 5.0)

X_norm = X_norm_all[:3200]
X_te_sh = X_norm_all[3200:] + X_sh_all[320:]
y_te_sh = [0] * len(X_norm_all[3200:]) + [1] * len(X_sh_all[320:])
X_sh = X_sh_all[:320]
X_nonmem = X_norm_all[: len(X_p11_A)]

# 3. Automatic Feature Bifurcation (rho_j > tau = 3.0)
d = len(X_norm[0])
tau = 3.0
id_cols, sig_cols, pop_stats = [], [], []

for j in range(d):
  p_col = [r[j] for r in X_norm]
  u_col = [r[j] for r in X_p11_A]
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
for row in X_p11_A:
  nr = list(row)
  for j in id_cols:
    nr[j] = random.gauss(pop_stats[j][0], pop_stats[j][1])
  for j in sig_cols:
    nr[j] = row[j] + random.gauss(0.0, 0.05)
  X_p11_san.append(nr)

print(
    f"=== REAL KAGGLE CREDIT CARD FRAUD RESULTS (Bifurcated {len(id_cols)} ID"
    f" cols, {len(sig_cols)} Signal cols) ==="
)
print(
    f"{'Method':32s} | {'Shared F1':9s} | {'P11 Attack':10s} |"
    f" {'Privacy AUC':11s}"
)
print("-" * 72)

for label, X_tr, y_tr in [
    (
        "1. Original (No Unlearning)",
        X_norm + X_sh + X_p11_A,
        [0] * len(X_norm) + [1] * len(X_sh) + [1] * len(X_p11_A),
    ),
    ("2. Standard Full-Wipe", X_norm + X_sh, [0] * len(X_norm) + [1] * len(X_sh)),
    (
        "3. Proposed Signal-Preserving",
        X_norm + X_sh + X_p11_san,
        [0] * len(X_norm) + [1] * len(X_sh) + [1] * len(X_p11_A),
    ),
]:
  m = PureLogisticModel(d).fit(X_tr, y_tr)
  sh_f1 = compute_f1(y_te_sh, m.predict(X_te_sh))
  att_r = sum(m.predict(X_te_p11_B)) / len(X_te_p11_B)
  p_auc = compute_auc(m.predict_proba(X_p11_A), m.predict_proba(X_nonmem))
  print(f"{label:32s} | {sh_f1:9.4f} | {att_r:10.4f} | {p_auc:11.4f}")
