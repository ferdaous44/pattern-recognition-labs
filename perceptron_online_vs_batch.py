"""
Perceptron — Online vs. Batch
-----------------------------
Interactive animation comparing online (single-sample) and
batch (full-gradient) perceptron learning on two Gaussian clusters.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button


# ============================================================
# Parameters
# ============================================================
ETA = 0.01
N   = 200
np.random.seed(0)


# ============================================================
# Data
# ============================================================
m1 = np.array([[ 4], [-4]])
m2 = np.array([[-4], [ 4]])
sigma1, sigma2 = 2.71, 2.35

p1 = sigma1 * np.random.randn(2, N) + m1
p2 = sigma2 * np.random.randn(2, N) + m2

X = np.hstack([p1, p2])                       # (2, 2N)
y = np.hstack([np.ones(N), -np.ones(N)])      # (2N,)


# ============================================================
# State container (no scattered globals)
# ============================================================
class State:
    def __init__(self):
        self.reset()

    def reset(self):
        self.w_online = np.random.randn(2) * 0.1
        self.b_online = 0.0
        self.w_batch  = self.w_online.copy()
        self.b_batch  = 0.0
        self.errors_online = []
        self.errors_batch  = []
        self.running = False
        self.solved  = False
        self.frame   = 0

state = State()


def count_errors(w, b):
    """Number of misclassified samples for given (w, b)."""
    pred = np.where(w @ X + b >= 0, 1, -1)
    return int(np.sum(pred != y))


# ============================================================
# Figure
# ============================================================
fig, (ax_data, ax_err) = plt.subplots(1, 2, figsize=(13, 5))
plt.subplots_adjust(bottom=0.18)

# ---- left: data + boundary
ax_data.scatter(p1[0], p1[1], color="gold",    alpha=0.7, label="+1")
ax_data.scatter(p2[0], p2[1], color="#C2185B", alpha=0.7, label="-1")
ax_data.set_xlim(-10, 10); ax_data.set_ylim(-10, 10)
ax_data.set_aspect("equal")
ax_data.set_title("Perceptron decision boundary")
ax_data.grid(alpha=0.3)
ax_data.legend(loc="upper right")

(line_plot,) = ax_data.plot([], [], "k-", lw=2)
text_iter = ax_data.text(-9.5, 9, "", fontsize=11)
text_err  = ax_data.text(-9.5, 8, "", fontsize=11, color="red")

# ---- right: error curves
ax_err.set_title("Errors per iteration")
ax_err.set_xlabel("Iteration")
ax_err.set_ylabel("# misclassified")
ax_err.grid(alpha=0.3)
(line_online,) = ax_err.plot([], [], "b-", label="Online")
(line_batch,)  = ax_err.plot([], [], "r-", label="Batch")
ax_err.legend()


# ============================================================
# Animation step
# ============================================================
def update(_):
    if not state.running or state.solved:
        return line_plot, line_online, line_batch, text_iter, text_err

    # ---- Online: update on first misclassified sample
    for i in range(X.shape[1]):
        net = state.w_online @ X[:, i] + state.b_online
        o   = 1 if net >= 0 else -1
        e   = y[i] - o
        if e != 0:
            state.w_online += ETA * e * X[:, i]
            state.b_online += ETA * e
            break

    # ---- Batch: full vectorised gradient
    pred  = np.where(state.w_batch @ X + state.b_batch >= 0, 1, -1)
    e_vec = y - pred
    state.w_batch += ETA * (X @ e_vec)
    state.b_batch += ETA * np.sum(e_vec)

    # ---- track errors (once)
    err_o = count_errors(state.w_online, state.b_online)
    err_b = count_errors(state.w_batch,  state.b_batch)
    state.errors_online.append(err_o)
    state.errors_batch.append(err_b)
    state.frame += 1

    if err_o == 0:
        state.solved = True

    # ---- update boundary line  w0*x + w1*y + b = 0
    if abs(state.w_online[1]) > 1e-9:
        xs = np.array([-10, 10])
        ys = -(state.w_online[0] * xs + state.b_online) / state.w_online[1]
        line_plot.set_data(xs, ys)

    line_online.set_data(range(len(state.errors_online)), state.errors_online)
    line_batch.set_data( range(len(state.errors_batch)),  state.errors_batch)

    n_iter = max(len(state.errors_online), 1)
    y_max  = max(max(state.errors_online + state.errors_batch, default=1), 1) + 5
    ax_err.set_xlim(0, n_iter)
    ax_err.set_ylim(0, y_max)

    text_iter.set_text(f"Iteration {state.frame}")
    text_err.set_text(f"Online: {err_o}  |  Batch: {err_b}")

    return line_plot, line_online, line_batch, text_iter, text_err


# ============================================================
# Buttons
# ============================================================
def start(_):  state.running = True
def stop(_):   state.running = False

def restart(_):
    state.reset()
    line_plot.set_data([], [])
    line_online.set_data([], [])
    line_batch.set_data([], [])
    text_iter.set_text("")
    text_err.set_text("")
    fig.canvas.draw_idle()

ax_start = plt.axes([0.15, 0.03, 0.18, 0.06])
ax_stop  = plt.axes([0.40, 0.03, 0.18, 0.06])
ax_reset = plt.axes([0.65, 0.03, 0.18, 0.06])
btn_start = Button(ax_start, "Start / Continue")
btn_stop  = Button(ax_stop,  "Stop")
btn_reset = Button(ax_reset, "Restart")
btn_start.on_clicked(start)
btn_stop.on_clicked(stop)
btn_reset.on_clicked(restart)


anim = FuncAnimation(fig, update, interval=60,
                     blit=False, cache_frame_data=False)
plt.show()
