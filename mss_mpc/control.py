"""
Model predictive controllers built on a learned meta-state-space model.

All controllers formulate a nonlinear program with CasADi's ``Opti`` stack and solve it with IPOPT.

Three controllers are available:

- `MetaMPC` -- regulation to a fixed meta-state / input reference with an (optional) terminal constraint.
- `MeanTrackingMetaMPC` -- MPC for tracking with an artificial reference, steering the predicted output mean towards
    a (possibly unreachable) output reference.
- `DistributionTrackingMetaMPC` -- MPC for tracking with an artificial reference, steering the whole predicted output
    distribution towards a reference PDF (KL-divergence based offset cost).
"""
import casadi as ca
import numpy as np
from matplotlib import pyplot as plt


class MetaMPC(object):
    """
    MPC regulating the meta-state to a fixed, precomputed reference.

    Parameters
    ----------
    time_horizon : int
        Prediction horizon ``N``.
    model : MetaModel
        Learned meta-state-space model providing ``f``, ``h_mean`` and the chance-constraint functions.
    z_ref : np.ndarray, shape (nz, 1)
        Meta-state reference. Also used as the terminal set center ``z*`` when ``terminal_cond`` is True.
    Q_z : np.ndarray, shape (nz, nz)
        Meta-state tracking weight.
    u_max, u_min : array_like, shape (nu,)
        Upper and lower input bounds.
    Q_u : np.ndarray, shape (nu, nu), optional
        Input tracking weight. Defaults to zero (no input penalty).
    u_ref : np.ndarray, shape (nu, 1), optional
        Input reference (the input that keeps the system at ``z_ref``). Defaults to zero.
    y_min, y_max : np.ndarray, shape (ny,), optional
        Lower / upper output bounds for the chance constraints. ``None`` disables the respective constraint. Defaults
        to ``None``.
    terminal_cond : bool, optional
        Whether to apply the terminal ingredients (terminal constraint and, if ``terminal_P`` is given, terminal
        cost) around ``z_ref``. If False, no terminal condition is applied and ``terminal_P``, ``terminal_eps`` and
        ``terminal_cost_weight`` are ignored. Defaults to True.
    y_min_prob, y_max_prob : float or array_like, optional
        Minimum required probability of satisfying the lower / upper output bound. Defaults to zero.
    monitor_sol : bool, optional
        If True, IPOPT timing is printed and solve statistics (time, iteration count) are recorded. Defaults to True.
    terminal_P : np.ndarray, shape (nz, nz), optional
        Terminal weight / ellipsoid shape matrix. If ``None`` (and ``terminal_cond`` is True) a terminal equality
        constraint is used and no terminal cost is added. Only used if ``terminal_cond`` is True. Defaults to ``None``.
    terminal_eps : float, optional
        Level of the terminal ellipsoid ``(z_N - z*)^T P (z_N - z*) <= eps``. Deaults to 1.
    terminal_cost_weight : float, optional
        Scaling of the terminal cost. Defaults to 1.
    """

    def __init__(self, time_horizon, model, z_ref, Q_z, u_max, u_min, Q_u=None, u_ref=None, y_min=None, y_max=None,
                 terminal_cond=True, y_min_prob=0., y_max_prob=0., monitor_sol=True, terminal_P=None, terminal_eps=1.,
                 terminal_cost_weight=1.):
        # Horizon and dimensions
        self.N = time_horizon
        self.nz = model.nz
        self.nu = model.nu
        self.ny = model.ny
        self.n_gauss = model.n_gauss_comp
        self.z = ca.MX.sym('z', self.nz, self.N)
        self.u = ca.MX.sym('u', self.nu, self.N)
        self.y = ca.MX.sym('y', self.ny, self.N)

        # Model functions (CasADi-compatible)
        self.f = model.f
        self.h_mean = model.h_mean
        self.lower_bound_chance_fun = model.compute_lower_bound_prob
        self.upper_bound_chance_fun = model.compute_upper_bound_prob

        # Input bounds
        self.u_max = u_max
        self.u_min = u_min

        # Cost weights and references
        self.Q_z = Q_z
        # self.z_ref = np.repeat(z_ref.reshape(-1, 1), self.N, axis=1)
        if Q_u is None:
            Q_u = np.zeros((self.nu, self.nu))
        self.Q_u = Q_u
        if u_ref is None:
            u_ref = np.zeros((self.nu, 1))
        self.z_ref = z_ref
        self.u_ref = u_ref

        # Output chance constraints; bounds are repeated for every Gaussian mixture component -> (ny, n_gauss)
        self.y_min = y_min
        self.y_max = y_max
        self.y_min_prob = y_min_prob
        self.y_max_prob = y_max_prob
        if y_min is not None:
            self.y_min = np.repeat(np.expand_dims(y_min, axis=1), model.n_gauss_comp, axis=1)
        if y_max is not None:
            self.y_max = np.repeat(np.expand_dims(y_max, axis=1), model.n_gauss_comp, axis=1)

        # Terminal ingredients
        self.terminal_cond = terminal_cond
        self.terminal_P = terminal_P
        self.terminal_eps = terminal_eps
        self.terminal_cost_weight = terminal_cost_weight

        # Initial guesses for the solver (warm start, shifted after each solve)
        self.Z_init = np.zeros((self.nz, self.N))
        self.U_init = np.zeros((self.nu, self.N - 1))

        # Solver statistics
        self.monitor_sol = monitor_sol
        self.time_proc = []
        self.time_wall = []
        self.iter_count = []

        self._init_optimizer()

    def _init_optimizer(self):
        """
        Build the parametric optimization problem (decision variables, parameters, constraints, cost) and
        configure IPOPT. Called once in the constructor; afterwards only parameter values are updated.
        """

        self.opti = ca.Opti()

        # Declare decision variables
        self.Z = self.opti.variable(self.nz, self.N + 1)  # state trajectory
        self.U = self.opti.variable(self.nu, self.N)  # input trajectory

        # Parameters for initial and terminal condition
        self.Z_0 = self.opti.parameter(self.nz, 1)
        if self.terminal_cond:
            self.z_ast = self.opti.parameter(self.nz, 1)
            self.opti.set_value(self.z_ast, self.z_ref[:, 0])
            if self.terminal_P is not None:
                self.par_P = self.opti.parameter(self.nz, self.nz)
                self.par_eps = self.opti.parameter()
                self.opti.set_value(self.par_P, self.terminal_P)
                self.opti.set_value(self.par_eps, self.terminal_eps)

        # Terminal constraint: equality if no P is given, ellipsoidal terminal set otherwise
        if self.terminal_cond and self.terminal_P is None:
            self.opti.subject_to(self.Z[:, -1] == self.z_ast)
        elif self.terminal_cond and self.terminal_P is not None:
            self.opti.subject_to((self.Z[:, -1] - self.z_ast).T @ self.par_P @ (self.Z[:, -1] - self.z_ast) <= self.par_eps)

        # Set constraints for initial value
        self.opti.subject_to(self.Z[:, 0] == self.Z_0)  # initial state

        # Meta-state dynamics z_{k+1} = f(z_k, u_k), k = 0..N-1 (evaluated for the whole horizon at once)
        z_pred = self.f(self.Z[:, :-1], self.U)
        self.opti.subject_to(self.Z[:, 1:] == z_pred)

        # Input constraints
        for i in range(self.nu):
            self.opti.subject_to(ca.vec(self.U[i, :]) >= self.u_min[i])
            self.opti.subject_to(ca.vec(self.U[i, :]) <= self.u_max[i])

        # Output chance constraints: P[y_k >= y_min] >= y_min_prob and P[y_k <= y_max] >= y_max_prob, k = 0..N-1
        if self.y_min is not None:
            Y_min_fulfilled_prob = self.lower_bound_chance_fun(self.y_min, self.Z[:, :-1], self.U)  # (N, ny)
            for i in range(self.N):
                for j in range(self.ny):
                    self.opti.subject_to(ca.vec(Y_min_fulfilled_prob[i, j]) >= self.y_min_prob)
        if self.y_max is not None:
            Y_max_fulfilled_prob = self.upper_bound_chance_fun(self.y_max, self.Z[:, :-1], self.U)
            for i in range(self.N):
                for j in range(self.ny):
                    self.opti.subject_to(ca.vec(Y_max_fulfilled_prob[i, j]) >= self.y_max_prob)

        # Set objective function
        self.opti.minimize(self.cost())

        # Solver setup
        if self.monitor_sol:
            p_opt = {'expand': False}
        else:
            p_opt = {'expand': False, 'print_time': 0}
        s_opts = {'max_iter': 2000,
                'print_level': 0,
                "tol": 1e-4,                # main stopping criterion
                "constr_viol_tol": 1e-4,
                "acceptable_tol": 1e-3,
                "acceptable_constr_viol_tol": 1e-3,
                "bound_relax_factor": 1e-8,
                # "hessian_approximation": "limited-memory",  # use limited memory BFGS
                "nlp_scaling_method": "gradient-based",
                "nlp_scaling_max_gradient": 10
        }
        self.opti.solver('ipopt', p_opt, s_opts)

    def compute_control(self, z_0):
        """
        Solve the MPC problem for the current meta-state.

        The previous solution, shifted by one step, is used as a warm start.

        Parameters
        ----------
        z_0 : array_like, shape (nz,) or (nz, 1)
            Current meta-state estimate (e.g. from ``MetaModel.estim_z0``).

        Returns
        -------
        u_opt : np.ndarray
            Optimal input sequence over the horizon, shape (nu, N) (flattened to (N,) by CasADi if nu = 1).
            Apply the first element in receding-horizon fashion.
        y_mean_opt : np.ndarray, shape (ny, 2)
            Predicted output mean for the first two steps of the optimal trajectory.
        cost_val : float
            Optimal cost value.
        """
        # Set new values for the opti initial parameters
        self.opti.set_value(self.Z_0, z_0)

        # Giving initial guesses
        self.opti.set_initial(self.Z[:, :-1], self.Z_init)
        self.opti.set_initial(self.U[:, :-1], self.U_init)
        self.opti.set_initial(self.Z[:, 0], z_0)

        sol = self.opti.solve()

        # Measurement of IPOPT CPU time
        if self.monitor_sol:
            self.time_proc.append(sol.stats()['t_proc_total'])
            self.time_wall.append(sol.stats()['t_wall_total'])
            self.iter_count.append(sol.stats()['iter_count'])

        # Saving solutions as initial guess for next step
        self.Z_init = sol.value(self.Z[:, 1:])
        self.U_init = sol.value(self.U[:, 1:])

        u_opt = sol.value(self.U)
        y_mean_opt = self.h_mean(sol.value(self.Z[:, 0:2]), sol.value(self.U[:, 0:2]))[0].full()
        cost_val = sol.value(self.cost())

        return u_opt, y_mean_opt, cost_val

    def cost(self):
        """
        Build the MPC objective as a CasADi expression of the decision variables.

        Returns
        -------
        casadi.MX
            Sum of the quadratic stage costs over the horizon plus, if ``terminal_cond`` is True and ``terminal_P`` is
            given, the weighted terminal cost.
        """
        stage_cost = 0.
        for i in range(self.N):
            stage_cost += (self.Z[:, i] - self.z_ref).T @ self.Q_z @ (self.Z[:, i] - self.z_ref) + (self.U[:, i] - self.u_ref).T @ self.Q_u @ (self.U[:, i] - self.u_ref)
        terminal_cost = 0.
        if self.terminal_cond and self.terminal_P is not None:
            terminal_cost += self.terminal_cost_weight * (self.z_ast - self.Z[:, -1]).T @ self.terminal_P @ (self.z_ast - self.Z[:, -1])
        return stage_cost + terminal_cost

    def plot_timing_data(self):
        """
        Show box plots of the recorded IPOPT wall time and iteration count.

        The first solve is excluded, as it includes setup overhead and starts from a cold initial guess.
        Requires ``monitor_sol=True``.
        """

        fig, ax = plt.subplots(1, 2, layout="tight")

        ax[0].boxplot(1000 * np.array(self.time_wall)[1:])
        ax[0].set_xlabel('Time')
        ax[0].set_ylabel('Wall time [ms]')
        ax[0].grid()

        ax[1].boxplot(np.array(self.iter_count)[1:])
        ax[1].set_xlabel('Iteration')
        ax[1].set_ylabel('Iteration count')
        ax[1].grid()

        plt.show()


class MeanTrackingMetaMPC(object):
    """
    MPC for tracking the output mean with an artificial reference.

    In addition to the meta-state / input trajectories, an artificial steady state is optimized. It must be an
    admissible equilibrium of the learned dynamics. The offset cost penalizes the deviation between the predicted mean
    associated with the artificial reference and the desired mean, optionally penalizing the standard deviation of the
    output pdf corresponding to the artificial reference. A small regularization around the center ``(z_c, u_c)`` is
    added to make the artificial reference well-posed. If ``y_ref`` is not reachable, the controller converges to the
    admissible steady state minimizing the offset cost.

    Parameters
    ----------
    time_horizon : int
        Prediction horizon ``N`` (number of meta-states in the trajectory, including ``z_0``).
    model : MetaModel
        Learned meta-state-space model.
    Q_z : np.ndarray, shape (nz, nz)
        Meta-state tracking weight (w.r.t. the artificial reference).
    Q_u : np.ndarray, shape (nu, nu)
        Input tracking weight (w.r.t. the artificial reference).
    u_max, u_min : array_like, shape (nu,) or (nu, 1)
        Upper and lower input bounds (also imposed on the artificial input ``u_s``).
    J_max : float
        Upper bound on the tracking cost ``J_N`` (stability-related constraint).
    zc_reg : np.ndarray, shape (nz,), optional
        Center ``z_c`` of the artificial meta-state regularization. Defaults to zero.
    uc_reg : np.ndarray, shape (nu,), optional
        Center ``u_c`` of the artificial input regularization. Defaults to zero.
    lambda_reg : float, optional
        Weight ``lambda`` of the artificial reference regularization. Defaults to 1e-4.
    y_min, y_max : np.ndarray, shape (ny,), optional
        Lower / upper output bounds for the chance constraints. ``None`` disables the respective constraint. defaults to
        ``None``.
    y_min_prob, y_max_prob : float or array_like, optional
        Minimum required probability of satisfying the lower / upper output bound. Defaults to zero.
    w_var : float, optional
        Weight of the output variance penalty at the artificial reference. Defaults to zero.
    monitor_sol : bool, optional
        If True, IPOPT timing is printed and solve statistics (time, iteration count) are recorded. Defaults to True.
    """

    def __init__(self, time_horizon, model, Q_z, Q_u, u_max, u_min, J_max, zc_reg=None, uc_reg=None, lambda_reg=1e-4,
                 y_min=None, y_max=None, y_min_prob=0., y_max_prob=0., w_var=0., monitor_sol=True):
        # Horizon and dimensions
        self.N = time_horizon
        self.nz = model.nz
        self.nu = model.nu
        self.ny = model.ny
        self.n_gauss = model.n_gauss_comp

        # Model functions (CasADi-compatible)
        self.f = model.f
        self.h_mean = model.h_mean
        self.h_std = model.h_std
        self.lower_bound_chance_fun = model.compute_lower_bound_prob
        self.upper_bound_chance_fun = model.compute_upper_bound_prob

        # Input bounds
        self.u_max = u_max
        self.u_min = u_min

        # Regularization of the artificial reference around (z_reg_center, u_reg_center)
        self.lambda_reg = lambda_reg
        if zc_reg is None:
            self.z_reg_center = np.zeros((self.nz, 1))
        else:
            self.z_reg_center = zc_reg.reshape(-1, 1)
        if uc_reg is None:
            self.u_reg_center = np.zeros((self.nu, 1))
        else:
            self.u_reg_center = uc_reg.reshape(-1, 1)

        # Cost weights
        self.J_max = J_max
        self.Q_z = Q_z
        self.Q_u = Q_u
        self.w_var = w_var

        # Output chance constraints; bounds are repeated for every Gaussian mixture component -> (ny, n_gauss)
        self.y_min = y_min
        self.y_max = y_max
        self.y_min_prob = y_min_prob
        self.y_max_prob = y_max_prob
        if y_min is not None:
            self.y_min = np.repeat(np.expand_dims(y_min, axis=1), model.n_gauss_comp, axis=1)
        if y_max is not None:
            self.y_max = np.repeat(np.expand_dims(y_max, axis=1), model.n_gauss_comp, axis=1)

        # Initial guesses for the solver (warm start, shifted after each solve)
        self.Z_init = np.zeros((self.nz, self.N - 1))
        self.U_init = np.zeros((self.nu, self.N - 1))

        # Solver statistics
        self.monitor_sol = monitor_sol
        self.time_proc = []
        self.time_wall = []
        self.iter_count = []

        self._init_optimizer()

    def _init_optimizer(self):
        """
        Build the parametric optimization problem (decision variables incl. the artificial reference, parameters,
        constraints, cost) and configure IPOPT. Called once in the constructor.
        """

        self.opti = ca.Opti()

        # Declare decision variables
        self.Z = self.opti.variable(self.nz, self.N)  # meta-state trajectory
        self.U = self.opti.variable(self.nu, self.N)  # input trajectory
        self.z_ref = self.opti.variable(self.nz, 1)  # meta-state artificial reference
        self.u_ref = self.opti.variable(self.nu, 1)  # input artificial reference

        # Parameter for initial condition
        self.Z_0 = self.opti.parameter(self.nz, 1)

        # parameter for output reference
        self.y_ref = self.opti.parameter(self.ny, 1)

        # Constraints for initial value
        self.opti.subject_to(self.Z[:, 0] == self.Z_0)  # initial state

        # prediction (dynamic constraints)
        z_pred = self.f(self.Z, self.U)
        self.opti.subject_to(self.Z[:, 1:] == z_pred[:, :-1])

        # Input constraints
        for i in range(self.nu):
            self.opti.subject_to(ca.vec(self.U[i, :]) >= self.u_min[i])
            self.opti.subject_to(ca.vec(self.U[i, :]) <= self.u_max[i])

        # Output chance constraints
        if self.y_min is not None:
            Y_min_fulfilled_prob = self.lower_bound_chance_fun(self.y_min, self.Z, self.U)  # (N, ny)
            for i in range(self.N):
                for j in range(self.ny):
                    self.opti.subject_to(ca.vec(Y_min_fulfilled_prob[i, j]) >= self.y_min_prob)
        if self.y_max is not None:
            Y_max_fulfilled_prob = self.upper_bound_chance_fun(self.y_max, self.Z, self.U)
            for i in range(self.N):
                for j in range(self.ny):
                    self.opti.subject_to(ca.vec(Y_max_fulfilled_prob[i, j]) >= self.y_max_prob)

        # artificial reference constraints: admissible equilibrium of the learned dynamics
        self.opti.subject_to(self.f(self.z_ref, self.u_ref) == self.z_ref)
        self.opti.subject_to(self.u_ref >= self.u_min)
        self.opti.subject_to(self.u_ref<= self.u_max)
        if self.y_min is not None:
            y_min_fulfilled_prob_ref = self.lower_bound_chance_fun(self.y_min, self.z_ref, self.u_ref)
            self.opti.subject_to(ca.vec(y_min_fulfilled_prob_ref) >= self.y_min_prob)
        if self.y_max is not None:
            y_max_fulfilled_prob_ref = self.upper_bound_chance_fun(self.y_max, self.z_ref, self.u_ref)
            self.opti.subject_to(ca.vec(y_max_fulfilled_prob_ref) >= self.y_max_prob)

        # stability-related constraint
        self.J_N_expr = self._stage_cost()  # store expression
        self.opti.subject_to(self.J_N_expr <= self.J_max)

        # Set objective function
        self.offset_cost_expr = self._offset_cost()  # separate method (cleaner)
        self.total_cost_expr = self.offset_cost_expr + self.J_N_expr

        self.opti.minimize(self.total_cost_expr)

        # Solver setup
        if self.monitor_sol:
            p_opt = {'expand': False}
        else:
            p_opt = {'expand': False, 'print_time': 0}
        s_opts = {'max_iter': 2000,
                'print_level': 0,
                "tol": 1e-4,                # main stopping criterion
                "constr_viol_tol": 1e-4,
                "acceptable_tol": 1e-3,
                "acceptable_constr_viol_tol": 1e-3,
                "bound_relax_factor": 1e-8,
                # "hessian_approximation": "limited-memory",  # use limited memory BFGS
                "nlp_scaling_method": "gradient-based",
                "nlp_scaling_max_gradient": 10
        }
        self.opti.solver('ipopt', p_opt, s_opts)

    def _stage_cost(self):
        """
        Tracking cost ``J_N`` of the trajectory w.r.t. the artificial reference.

        Returns
        -------
        casadi.MX
            ``sum_{k=0}^{N-1} ||z_k - z_s||_{Q_z}^2 + ||u_k - u_s||_{Q_u}^2``.
        """
        cost = 0
        for i in range(self.N):
            dz = self.Z[:, i] - self.z_ref
            du = self.U[:, i] - self.u_ref
            cost += dz.T @ self.Q_z @ dz + du.T @ self.Q_u @ du
        return cost

    def _offset_cost(self):
        """
        Offset cost penalizing the mismatch between the artificial reference and the output reference.

        Returns
        -------
        casadi.MX
            Squared distance of the predicted output mean at ``(z_s, u_s)`` from ``y_ref``, plus ``w_var`` times the
            squared norm of the predicted output variance, plus the ``lambda_reg``-weighted regularization of
            ``(z_s, u_s)`` around ``(z_c, u_c)``.
        """
        # mean mismatch and variance of the output mixture at the artificial reference
        mean_diff = self.y_ref - self.h_mean(self.z_ref, self.u_ref)
        var_ref = self.h_std(self.z_ref, self.u_ref)** 2
        offset_cost = mean_diff.T @ mean_diff + self.w_var * (var_ref.T @ var_ref)
        # regularization keeps the artificial reference close to (z_c, u_c), making it unique
        offset_cost += self.lambda_reg * ((self.z_ref - self.z_reg_center).T @ (self.z_ref - self.z_reg_center) +
                                          (self.u_ref - self.u_reg_center).T @ (self.u_ref - self.u_reg_center))
        return offset_cost

    def compute_control(self, z_0, y_ref):
        """
        Solve the tracking MPC problem for the current meta-state and output reference.

        The previous solution, shifted by one step, is used as a warm start.

        Parameters
        ----------
        z_0 : array_like, shape (nz,) or (nz, 1)
            Current meta-state estimate (e.g. from ``MetaModel.estim_z0``).
        y_ref : array_like, shape (ny,) or (ny, 1)
            Desired output mean (in physical, non-normalized units).

        Returns
        -------
        u_opt : np.ndarray
            Optimal input sequence, shape (nu, N) (flattened to (N,) by CasADi if nu = 1).
            Apply the first element in receding-horizon fashion.
        J_N_val : float
            Optimal tracking cost ``J_N``.
        offset_cost_val : float
            Optimal offset cost ``V_O``.
        """
        # Set new values for initial meta-state and output reference
        self.opti.set_value(self.Z_0, z_0)
        self.opti.set_value(self.y_ref, y_ref)

        # Giving initial guesses
        self.opti.set_initial(self.Z[:, :-1], self.Z_init)
        self.opti.set_initial(self.U[:, :-1], self.U_init)
        self.opti.set_initial(self.Z[:, 0], z_0)

        sol = self.opti.solve()

        # Measurement of IPOPT CPU time
        if self.monitor_sol:
            self.time_proc.append(sol.stats()['t_proc_total'])
            self.time_wall.append(sol.stats()['t_wall_total'])
            self.iter_count.append(sol.stats()['iter_count'])

        # Saving solutions as initial guess for next step
        self.Z_init = sol.value(self.Z[:, 1:])
        self.U_init = sol.value(self.U[:, 1:])

        u_opt = sol.value(self.U)

        J_N_val = sol.value(self.J_N_expr)
        offset_cost_val = sol.value(self.offset_cost_expr)

        return u_opt, J_N_val, offset_cost_val

    def plot_timing_data(self):
        """
        Show box plots of the recorded IPOPT wall time and iteration count.

        The first solve is excluded, as it includes setup overhead and starts from a cold initial guess.
        Requires ``monitor_sol=True``.
        """

        fig, ax = plt.subplots(1, 2, layout="tight")

        ax[0].boxplot(1000 * np.array(self.time_wall)[1:])
        ax[0].set_xlabel('Time')
        ax[0].set_ylabel('Wall time [ms]')
        ax[0].grid()

        ax[1].boxplot(np.array(self.iter_count)[1:])
        ax[1].set_xlabel('Iteration')
        ax[1].set_ylabel('Iteration count')
        ax[1].grid()

        plt.show()


class DistributionTrackingMetaMPC(MeanTrackingMetaMPC):
    """
    MPC for tracking a reference output *distribution* with an artificial reference.

    Same formulation as `MeanTrackingMetaMPC` (artificial admissible steady state, tracking cost ``J_N`` with
    ``J_N <= J_max``, chance constraints), but the offset cost is a sample-based approximation of the Kullback-Leibler
    divergence between the reference output PDF ``p_ref`` and the predicted output PDF at the artificial reference.

    Currently only the single-output case (``ny = 1``) is supported.

    Parameters
    ----------
    time_horizon : int
        Prediction horizon ``N`` (number of meta-states in the trajectory, including ``z_0``).
    model : MetaModel
        Learned meta-state-space model.
    Q_z : np.ndarray, shape (nz, nz)
        Meta-state tracking weight (w.r.t. the artificial reference).
    Q_u : np.ndarray, shape (nu, nu)
        Input tracking weight (w.r.t. the artificial reference).
    u_max, u_min : array_like, shape (nu,) or (nu, 1)
        Upper and lower input bounds (also imposed on the artificial input ``u_s``).
    J_max : float
        Upper bound on the tracking cost ``J_N`` (stability-related constraint).
    KL_grid_M : int
        Number ``M`` of evaluation points used to approximate the KL divergence.
    zc_reg : np.ndarray, shape (nz,), optional
        Center ``z_c`` of the artificial meta-state regularization. Defaults to zero.
    uc_reg : np.ndarray, shape (nu,), optional
        Center ``u_c`` of the artificial input regularization. Defaults to zero.
    lambda_reg : float, optional
        Weight ``lambda`` of the artificial reference regularization. Defaults to 1e-4.
    y_min, y_max : np.ndarray, shape (ny,), optional
        Lower / upper output bounds for the chance constraints. ``None`` disables the respective constraint. defaults to
        ``None``.
    y_min_prob, y_max_prob : float or array_like, optional
        Minimum required probability of satisfying the lower / upper output bound. Defaults to zero.
    monitor_sol : bool, optional
        If True, IPOPT timing is printed and solve statistics (time, iteration count) are recorded. Defaults to True.
    """

    def __init__(self, time_horizon, model, Q_z, Q_u, u_max, u_min, J_max, KL_grid_M, zc_reg=None, uc_reg=None,
                 lambda_reg=1e-4, y_min=None, y_max=None, y_min_prob=0., y_max_prob=0., monitor_sol=True):
        # must be set before super().__init__, as it calls _init_optimizer()
        self.KL_grid_M = KL_grid_M
        self.pdf_vals = model.pdf_vals
        super().__init__(time_horizon=time_horizon, model=model, Q_z=Q_z, Q_u=Q_u, u_max=u_max, u_min=u_min,
                         J_max=J_max, lambda_reg=lambda_reg, y_min=y_min, y_max=y_max, y_min_prob=y_min_prob,
                         y_max_prob=y_max_prob, monitor_sol=monitor_sol, zc_reg=zc_reg, uc_reg=uc_reg)

    def _init_optimizer(self):
        """
        Build the optimization problem. Identical to `MeanTrackingMetaMPC._init_optimizer`, except that the
        output reference is given by the parameters ``y_ref`` (evaluation points, shape (ny, M)) and ``p_ref``
        (reference PDF values at those points, shape (ny, M)).
        """

        self.opti = ca.Opti()

        # Declare decision variables
        self.Z = self.opti.variable(self.nz, self.N)  # meta-state trajectory
        self.U = self.opti.variable(self.nu, self.N)  # input trajectory
        self.z_ref = self.opti.variable(self.nz, 1)  # meta-state artificial reference
        self.u_ref = self.opti.variable(self.nu, 1)  # input artificial reference

        # Parameter for initial condition
        self.Z_0 = self.opti.parameter(self.nz, 1)

        # parameters for output PDF reference
        self.p_ref = self.opti.parameter(self.ny, self.KL_grid_M)  # reference PDF values p_ref(y_i)
        self.y_ref = self.opti.parameter(self.ny, self.KL_grid_M)  # evaluation points y_i

        # Constraints for initial value
        self.opti.subject_to(self.Z[:, 0] == self.Z_0)  # initial state

        # prediction (dynamic constraints)
        z_pred = self.f(self.Z, self.U)
        self.opti.subject_to(self.Z[:, 1:] == z_pred[:, :-1])

        # Input constraints
        for i in range(self.nu):
            self.opti.subject_to(ca.vec(self.U[i, :]) >= self.u_min[i])
            self.opti.subject_to(ca.vec(self.U[i, :]) <= self.u_max[i])

        # Output chance constraints
        if self.y_min is not None:
            Y_min_fulfilled_prob = self.lower_bound_chance_fun(self.y_min, self.Z, self.U)  # (N, ny)
            for i in range(self.N):
                for j in range(self.ny):
                    self.opti.subject_to(ca.vec(Y_min_fulfilled_prob[i, j]) >= self.y_min_prob)
        if self.y_max is not None:
            Y_max_fulfilled_prob = self.upper_bound_chance_fun(self.y_max, self.Z, self.U)
            for i in range(self.N):
                for j in range(self.ny):
                    self.opti.subject_to(ca.vec(Y_max_fulfilled_prob[i, j]) >= self.y_max_prob)

        # artificial reference constraints: admissible equilibrium of the learned dynamics
        self.opti.subject_to(self.f(self.z_ref, self.u_ref) == self.z_ref)
        self.opti.subject_to(self.u_ref >= self.u_min)
        self.opti.subject_to(self.u_ref<= self.u_max)
        if self.y_min is not None:
            y_min_fulfilled_prob_ref = self.lower_bound_chance_fun(self.y_min, self.z_ref, self.u_ref)
            self.opti.subject_to(ca.vec(y_min_fulfilled_prob_ref) >= self.y_min_prob)
        if self.y_max is not None:
            y_max_fulfilled_prob_ref = self.upper_bound_chance_fun(self.y_max, self.z_ref, self.u_ref)
            self.opti.subject_to(ca.vec(y_max_fulfilled_prob_ref) >= self.y_max_prob)

        # stability-related constraint
        self.J_N_expr = self._stage_cost()  # store expression
        self.opti.subject_to(self.J_N_expr <= self.J_max)

        # Set objective function
        self.offset_cost_expr = self._offset_cost()  # separate method (cleaner)
        self.total_cost_expr = self.offset_cost_expr + self.J_N_expr

        self.opti.minimize(self.total_cost_expr)

        # Solver setup
        if self.monitor_sol:
            p_opt = {'expand': False}
        else:
            p_opt = {'expand': False, 'print_time': 0}
        s_opts = {'max_iter': 2000,
                'print_level': 0,
                "tol": 1e-4,                # main stopping criterion
                "constr_viol_tol": 1e-4,
                "acceptable_tol": 1e-3,
                "acceptable_constr_viol_tol": 1e-3,
                "bound_relax_factor": 1e-8,
                # "hessian_approximation": "limited-memory",  # use limited memory BFGS
                "nlp_scaling_method": "gradient-based",
                "nlp_scaling_max_gradient": 10
        }
        self.opti.solver('ipopt', p_opt, s_opts)

    def _offset_cost(self):
        """
        KL-divergence based offset cost between the reference PDF and the predicted output PDF at the artificial
        reference, plus the artificial reference regularization.

        Returns
        -------
        casadi.MX
            ``1/M * sum_i min(log p_ref(y_i) - log p_hat(y_i | z_s, u_s), 50) + lambda_reg * (||z_s - z_c||^2 +
            ||u_s - u_c||^2)``.
        """
        # predicted output PDF at the artificial reference, evaluated at the M points y_i
        p_hat = self.pdf_vals(self.y_ref, self.z_ref, self.u_ref)
        offset_cost = 0.
        max_log = 50  # or 20–100 depending on scaling

        # Monte Carlo estimate of KL(p_ref || p_hat) (assuming y_i ~ p_ref)
        for i in range(self.KL_grid_M):
            # this is only viable for the single output case, for MIMO systems this should include a product operator
            # (or implement pdf_vals fun as a probability, not a multivariate PDF)
            log_diff = ca.log(self.p_ref[:, i]) - ca.log(p_hat[:, i])
            log_diff = ca.fmin(log_diff, max_log)  # clip to avoid blow-up where p_hat -> 0
            offset_cost += log_diff / self.KL_grid_M

        # regularization keeps the artificial reference close to (z_c, u_c), making it unique
        offset_cost += self.lambda_reg * ((self.z_ref - self.z_reg_center).T @ (self.z_ref - self.z_reg_center) +
                                          (self.u_ref - self.u_reg_center).T @ (self.u_ref - self.u_reg_center))

        return offset_cost

    def compute_control(self, z_0, y_ref, p_ref):
        """
        Solve the distribution tracking MPC problem for the current meta-state and reference PDF.

        Parameters
        ----------
        z_0 : array_like, shape (nz,) or (nz, 1)
            Current meta-state estimate.
        y_ref : array_like, shape (ny, M)
            Evaluation points ``y_i`` of the reference distribution (physical units).
        p_ref : array_like, shape (ny, M)
            Reference PDF values ``p_ref(y_i)`` at the evaluation points (must be strictly positive).

        Returns
        -------
        u_opt : np.ndarray
            Optimal input sequence, shape (nu, N) (flattened to (N,) by CasADi if nu = 1).
        J_N_val : float
            Optimal tracking cost ``J_N``.
        offset_cost_val : float
            Optimal offset (KL) cost ``V_O``.
        """
        self.opti.set_value(self.p_ref, p_ref)

        u_opt, J_N_val, offset_cost_val = super().compute_control(z_0, y_ref)

        return u_opt, J_N_val, offset_cost_val
