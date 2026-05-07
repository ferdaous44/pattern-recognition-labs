"""
Bayesian Decision Theory
------------------------
Compares three classifiers on two 2-D Gaussian classes:
    1. Maximum-Likelihood (ML)
    2. Bayesian (MAP / posterior)
    3. Minimum-Risk with asymmetric costs
"""

import numpy as np
import matplotlib.pyplot as plt


np.random.seed(42)

# ============================================================
# 1. Parameters
# ============================================================
N  = 200
m1 = np.array([ 4.0, -4.0])
m2 = np.array([-4.0,  4.0])
s1, s2 = 1.5, 2.8

P1, P2 = 0.5, 0.5            # priors
LAMBDA_12 = 5.0              
LAMBDA_21 = 3.0              


# ============================================================
# 2. Synthetic data
# ============================================================
p1 = s1 * np.random.randn(2, N) + m1[:, None]
p2 = s2 * np.random.randn(2, N) + m2[:, None]

P = np.hstack((p1, p2))                    # shape (2, 2N)
T = np.hstack((np.ones(N), np.zeros(N)))  


# ============================================================
# 3. Vectorised likelihood / posterior / risk
# ============================================================
def likelihood(X, mu, sigma):
    """Spherical-Gaussian likelihood (proportional to N(mu, sigma^2 I))."""
    d2 = np.sum((X - mu[:, None]) ** 2, axis=0)
    return np.exp(-d2 / (2 * sigma ** 2))


def posteriors(X):
    f1 = likelihood(X, m1, s1) * P1
    f2 = likelihood(X, m2, s2) * P2
    Z  = f1 + f2
    return f1 / Z, f2 / Z


def risks(X):
    post1, post2 = posteriors(X)
    R1 = LAMBDA_12 * post2     # risk of predicting w1
    R2 = LAMBDA_21 * post1     # risk of predicting w2
    return R1, R2


# ============================================================
# 4. Classify the sample points
# ============================================================
f1, f2          = likelihood(P, m1, s1), likelihood(P, m2, s2)
post1, post2    = posteriors(P)
R1, R2          = risks(P)

S_ml    = (f1     > f2   ).astype(int)
S_bayes = (post1  > post2).astype(int)
S_risk  = (R1     < R2   ).astype(int)


def report(name, S):
    err = int(np.sum(np.abs(T - S)))
    print(f"{name:<22s} errors: {err:>3d}/{2*N}  ({err/(2*N)*100:5.2f} %)")

print("Classification results")
print("-" * 50)
report("ML classifier",         S_ml)
report("Bayesian classifier",   S_bayes)
report("Risk-based classifier", S_risk)
print()


# ============================================================
# 5. Decision functions on a grid (fully vectorised)
# ============================================================
xv, yv = np.meshgrid(np.linspace(-10, 10, 300),
                     np.linspace(-10, 10, 300))
grid   = np.vstack([xv.ravel(), yv.ravel()])

f1g, f2g       = likelihood(grid, m1, s1), likelihood(grid, m2, s2)
post1g         = (f1g * P1) / (f1g * P1 + f2g * P2)
post2g         = 1.0 - post1g

F_ml    = (np.log(f1g + 1e-300) - np.log(f2g + 1e-300)).reshape(xv.shape)
F_bayes = (post1g - 0.5).reshape(xv.shape)
F_risk  = (LAMBDA_21 * post1g - LAMBDA_12 * post2g).reshape(xv.shape)
Post    = post1g.reshape(xv.shape)


# ============================================================
# 6. Combined 2-D figure
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(13, 11))


def scatter_classes(ax):
    ax.scatter(p1[0], p1[1], color="black",  s=12, label="Class 1")
    ax.scatter(p2[0], p2[1], color="salmon", s=12, label="Class 2")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")


# (a) ML
scatter_classes(axes[0, 0])
axes[0, 0].contour(xv, yv, F_ml, levels=[0], colors="blue", linewidths=2)
axes[0, 0].set_title("ML decision boundary")

# (b) Bayesian
scatter_classes(axes[0, 1])
axes[0, 1].contour(xv, yv, F_bayes, levels=[0], colors="green", linewidths=2)
axes[0, 1].set_title("Bayesian decision boundary")

# (c) Risk
scatter_classes(axes[1, 0])
axes[1, 0].contour(xv, yv, F_risk, levels=[0], colors="red", linewidths=2)
axes[1, 0].set_title(f"Risk-based boundary  (λ12={LAMBDA_12}, λ21={LAMBDA_21})")

# (d) Posterior heat-map
ax = axes[1, 1]
hm = ax.contourf(xv, yv, Post, levels=50, cmap="coolwarm")
ax.contour(xv, yv, Post, levels=[0.5], colors="black", linewidths=2)
ax.set_aspect("equal")
ax.set_title("Posterior  P(w1 | x)")
fig.colorbar(hm, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig("decision_boundaries.png", dpi=120, bbox_inches="tight")
plt.show()


# ============================================================
# 7. 3-D view of all three decision functions
# ============================================================
fig = plt.figure(figsize=(11, 8))
ax  = fig.add_subplot(111, projection="3d")

ax.plot_surface(xv, yv, F_ml,    cmap="Blues",  alpha=0.45)
ax.plot_surface(xv, yv, F_bayes, cmap="Greens", alpha=0.45)
ax.plot_surface(xv, yv, F_risk,  cmap="Reds",   alpha=0.45)

ax.set_title("Decision functions — ML (blue), Bayesian (green), Risk (red)")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("decision value")
ax.view_init(30, 40)
plt.tight_layout()
plt.show()
