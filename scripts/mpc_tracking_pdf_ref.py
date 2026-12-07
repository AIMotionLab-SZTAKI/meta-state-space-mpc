from mss_mpc.control import DistributionTrackingMetaMPC
from mss_mpc.models import MetaModel
import numpy as np
from matplotlib import pyplot as plt
from scipy.stats import gamma, beta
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
Q_z = 1. * np.eye(3)
Q_u = np.array([[1.]])

# load model and data files
cwd = os.path.dirname(os.path.abspath(__file__))
model_folder = os.path.join(cwd, "..", "model")
meta_model = MetaModel(nu=1, ny=1, model_folder=model_folder)

KL_approx_grid = 100

# minimum-norm set-point as the regularization center
zc_reg = np.array([0.90069767, -0.26282951, -0.75799133])
uc_reg = np.array([0.5916627168723201])

# initialize controller
controller = DistributionTrackingMetaMPC(time_horizon=N, model=meta_model, Q_z=Q_z, Q_u=Q_u, u_max=u_max, u_min=u_min,
                                         J_max=J_max, monitor_sol=True, lambda_reg=1e-6, KL_grid_M=KL_approx_grid,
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

yref1 = gamma.rvs(a=1.5, scale=0.1, loc=1.15, size=(KL_approx_grid,))
pref1 = gamma.pdf(yref1, a=1.5, scale=0.1, loc=1.15)

yref2 = beta.rvs(a=4., b=1.5, loc=2.35, size=(KL_approx_grid,))
pref2 = beta.pdf(yref2, a=4., b=1.5, loc=2.35)

yref = yref1.copy()
pref = pref1.copy()

# simulate with control
for i in range(2000):
    # estimate z0
    z0 = meta_model.estim_z0(u_hist, y_hist)

    if i == 1000:
        yref = yref2.copy()
        pref = pref2.copy()

    # compute control input
    try:
        u_seq, _, _ = controller.compute_control(z0, yref, pref)
        u = u_seq[0]
        j = 0
    except:
         if i == 0:
            raise ValueError
         u = u_seq[j+1]
         j = j+1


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
U = np.array(U)
t = np.arange(Y.shape[0])

wall_times = np.array(controller.time_wall)
print(f"Avg. wall-time: {1000.*np.mean(wall_times)} ms (max: {1000.*np.max(wall_times)} ms)")

fig, ax = plt.subplots(2, 1, sharex=True, layout="tight")

ax[0].plot(t[meta_model.n:], U[meta_model.n:], '.')
ax[0].axhline(u_min[0], c='k', ls='--')
ax[0].axhline(u_max[0], c='k', ls='--', label='Constraints')
ax[0].legend()
ax[0].set_ylabel('u')
ax[0].grid()

ax[1].plot(t[meta_model.n:], Y[meta_model.n:], label="Output")
ax[1].set_ylabel('y')
ax[1].set_xlabel('Time index')
ax[1].legend()
ax[1].grid()

plt.show(block=False)

plt.figure()
plt.hist(Y[50:1000], bins=50, density=True, label="True PDF (ref 1)")
plt.hist(Y[1050:], bins=50, density=True, label="True PDF (ref 2)")
plt.plot(yref1, pref1, 'r.', label="Reference 1")
plt.plot(yref2, pref2, 'g.', label="Reference 2")
plt.legend()
plt.show()

controller.plot_timing_data()
