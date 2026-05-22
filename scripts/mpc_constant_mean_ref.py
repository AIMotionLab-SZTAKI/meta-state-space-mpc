from mss_mpc.control import MetaMPC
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
N = 25
y_ref = np.array([1.])
u_min = [0.]
u_max = [5.]

# V1
y_max = np.array([1.4])
y_max_prob = np.array([0.8])
Q_z = np.diag([1.5, 15., 2.5])
Q_u = np.array([[1.]])
z_ast = np.array([0.80524118, -0.2533505, -0.65610662]).reshape(-1, 1)
u_ast = np.array([[0.8709617215335554]])
terminal_P = np.array([[ 6.05005246, 0.63965393, -3.52498294], [0.63965393, 15.41599786, -0.56126856], [-3.52498294, -0.56126856, 5.71121657]])
terminal_eps = 1e-3

# load model and data files
cwd = os.path.dirname(os.path.abspath(__file__))
model_folder = os.path.join(cwd, "..", "model")
meta_model = MetaModel(nu=1, ny=1, model_folder=model_folder)

# initialize controller
controller = MetaMPC(N, meta_model, z_ast, Q_z, u_max, u_min, Q_u=Q_u, u_ref=u_ast, y_max=y_max, y_max_prob=y_max_prob, terminal_cond=True,
                     terminal_P=terminal_P, terminal_eps=terminal_eps, monitor_sol=True)

# init plant
sys = ExampleSys()
x0 = np.array([0., 0.])

# simulate for n number of steps with zero control input
U = []
Y = []
x = x0.copy()
u0 = u_ast[0,0]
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
Y_pred = []
Min_prob = []

for i in range(500):
    # estimate z0
    z0 = meta_model.estim_z0(u_hist, y_hist)

    try:
        u_seq, y_mean_pred, _ = controller.compute_control(z0)
        u = u_seq[0]
        j = 0
        chance_constr = meta_model.compute_upper_bound_prob(y_max, z0.reshape(-1, 1), np.array([[u]]))
    except:
        if i == 0:
            # try from alternative set-point
            Q_z = np.diag([1.4, 15., 2.])
            Q_u = np.array([[1.75]])
            z_ast = np.array([0.84367242, -0.25719577, -0.69777443]).reshape(-1, 1)
            u_ast = np.array([[0.7584978037456238]])
            terminal_P = np.array([[ 5.46919504, 0.53897014, -3.12239376], [0.53897014, 15.39090697, -0.46931345], [-3.12239376, -0.46931345, 4.87585116]])
            terminal_eps = 1e-3
            controller = MetaMPC(N, meta_model, z_ast, Q_z, u_max, u_min, Q_u=Q_u, u_ref=u_ast, y_max=y_max,
                                 y_max_prob=y_max_prob, terminal_cond=True,
                                 terminal_P=terminal_P, terminal_eps=terminal_eps, monitor_sol=True)
            u_seq, y_mean_pred, _ = controller.compute_control(z0)
            u = u_seq[0]
            j = 0
            chance_constr = meta_model.compute_upper_bound_prob(y_max, z0.reshape(-1, 1), np.array([[u]]))
        u = u_seq[j+1]
        j = j+1

    Min_prob.append(chance_constr)

    # advance state and output
    y = sys.h(x)
    x = sys.f(x, u)

    # save sata
    Y.append(y)
    Y_pred.append(y_mean_pred[0,0])
    U.append(u)
    # Soft_const.append(soft_constr_val)

    # save IO history for encoder
    u_hist = np.roll(u_hist, -1)
    u_hist[-1] = u
    y_hist = np.roll(y_hist, -1)
    y_hist[-1] = y

Y = np.array(Y)
Y_pred = np.array(Y_pred)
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

ax[0].plot(t, U, '.')
ax[0].axvline(t[meta_model.n-1], c='k', ls='-.')
ax[0].axhline(u_min[0], c='k', ls='--')
ax[0].axhline(u_max[0], c='k', ls='--', label='Constraints')
ax[0].legend()
ax[0].set_ylabel('u')
ax[0].grid()

ax[1].plot(t, Y, label="Output")
ax[1].axhline(y_max[0], c='k', ls='--')
ax[1].plot(t, y_ref * np.ones_like(Y), 'k', label="Reference")
ax[1].axvline(t[meta_model.n-1], c='k', ls='-.')
ax[1].set_ylabel('y')
ax[1].set_xlabel('Time index')
ax[1].legend()
ax[1].grid()

plt.show(block=False)

plt.figure()
plt.hist(Y[100:], bins=25, density=True, label="System output PDF")
plt.axvline(np.mean(Y[100:]), c='k', ls=':', label="System mean")
plt.axvline(y_ref[0], c='r', ls='--', label="Desired mean")
plt.legend()
plt.xlabel('y')
plt.ylabel('p(y)')
plt.show()

y_grid = np.linspace(0, 5, 500)

plt.figure()
plt.hist(Y[100:], density=True, bins=25, label="System output PDF")
plt.plot(y_grid, meta_model.prob(y_grid, z_ast.reshape(-1, 1), u_ast.reshape(-1, 1)), c='r', label="Desired PDF")
plt.xlim([0, 5])
plt.legend()
plt.xlabel(r'$y_\mathrm{norm}$')
plt.ylabel(r'$p(y_\mathrm{norm})$')
plt.show()

controller.plot_timing_data()
