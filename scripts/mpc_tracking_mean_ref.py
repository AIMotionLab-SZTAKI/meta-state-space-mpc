from mss_mpc.control import MeanTrackingMetaMPC
from mss_mpc.models import MetaModel
import numpy as np
from matplotlib import pyplot as plt
import os


class ExampleSys(object):
    def __init__(self):
        super().__init__()

    def f(self, x, u):
        x0_plus = (0.2 + 0.8 * np.exp(-(x[1] + np.random.uniform(low=-0.1, high=0.1)) ** 2)) * x[0] + 0.3 * np.sin(x[1]) + u
        x1_plus = -0.4 * x[0] + (0.7 + 0.3 * np.sin(np.random.uniform(low=-np.pi, high=np.pi))) * x[1]
        return np.array([x0_plus, x1_plus])

    def h(self, x):
        return x[0] + np.random.normal(loc=0., scale=0.0)


# MPC parameters
N = 60
J_max = 0.15
y_ref = np.array([1.])
u_min = [0.]
u_max = [5.]

y_max = np.array([3.])
y_max_prob = np.array([0.9])
Q_z = 1. * np.eye(3)
Q_u = np.array([[1.]])

# regularization center (corresponding to y_mean = 2
zc_reg = np.array([0.53730411, -0.22341256, -0.35938393])
uc_reg = np.array([1.657326938250166])

# load model and data files
cwd = os.path.dirname(os.path.abspath(__file__))
model_folder = os.path.join(cwd, "..", "model")
meta_model = MetaModel(nu=1, ny=1, model_folder=model_folder)

# initialize controller
controller = MeanTrackingMetaMPC(time_horizon=N, model=meta_model, Q_z=Q_z, Q_u=Q_u, u_max=u_max, u_min=u_min,
                                 y_max=y_max, y_max_prob=y_max_prob, J_max=J_max, monitor_sol=True, lambda_reg=1e-6,
                                 zc_reg=zc_reg, uc_reg=uc_reg)

# init plant
sys = ExampleSys()
x0 = np.array([0., 0.])

# simulate for n number of steps with zero control input
U = []
Y = []
x = x0.copy()
u0 = 0.8
y_hist = np.zeros(meta_model.n)
u_hist = np.zeros(meta_model.n)
for i in range(meta_model.n):
    y = sys.h(x)
    x = sys.f(x, u0)
    y_hist[i] = y
    u_hist[i] = u0
    Y.append(y)
    U.append(u0)

# simulate with control
Min_prob = []
Y_ref = []

y_ref = 1.

for i in range(1000):
    # estimate z0
    z0 = meta_model.estim_z0(u_hist, y_hist)

    if i == 200:
        y_ref = 1.5
    if i == 400:
            y_ref = 2.
    if i == 600:
        y_ref = 2.5
    if i == 800:
        y_ref = 3.
    Y_ref.append(y_ref)
    try:
        u_seq, _, _ = controller.compute_control(z0, y_ref)
        u = u_seq[0]
        j = 0
        chance_constr = meta_model.compute_upper_bound_prob(y_max, z0.reshape(-1, 1), np.array([[u]]))
    except:
        if i == 0:
           raise ValueError
        u = u_seq[j+1]
        j = j+1

    Min_prob.append(chance_constr)

    # advance state and output
    y = sys.h(x)
    x = sys.f(x, u)

    # save sata
    Y.append(y)
    U.append(u)

    # save IO history for encoder
    u_hist = np.roll(u_hist, -1)
    u_hist[-1] = u
    y_hist = np.roll(y_hist, -1)
    y_hist[-1] = y

Y = np.array(Y)
Y_ref = np.array(Y_ref)
U = np.array(U)
t = np.arange(Y.shape[0])
Min_prob = np.array(Min_prob).reshape(-1)

wall_times = np.array(controller.time_wall)
print(f"Avg. wall-time: {1000.*np.mean(wall_times)} ms (max: {1000.*np.max(wall_times)} ms)")

plt.figure()
plt.plot(t[meta_model.n:], Min_prob)
plt.axhline(y_max_prob[0], c='k', ls='--')
plt.xlabel('Time')
plt.ylabel('Chance constraint prob.')
plt.show()

fig, ax = plt.subplots(2, 1, sharex=True, layout="tight")

ax[0].plot(t[meta_model.n:], U[meta_model.n:], '.')
ax[0].axhline(u_min[0], c='k', ls='--')
ax[0].axhline(u_max[0], c='k', ls='--', label='Constraints')
ax[0].legend()
ax[0].set_ylabel('u')
ax[0].grid()

ax[1].plot(t[meta_model.n:], Y[meta_model.n:], label="Output")
ax[1].axhline(y_max[0], c='k', ls='--')
ax[1].plot(t[meta_model.n:], Y_ref, 'k', label="Reference")
ax[1].set_ylabel('y')
ax[1].set_xlabel('Time index')
ax[1].legend()
ax[1].grid()

plt.show(block=False)

controller.plot_timing_data()
