import casadi as ca
import numpy as np
from matplotlib import pyplot as plt


class MetaMPC(object):
    def __init__(self, time_horizon, model, z_ref, Q_z, u_max, u_min, Q_u=None, u_ref=None, y_min=None, y_max=None, terminal_cond=True,
                 y_min_prob=0., y_max_prob=0., monitor_sol=True, terminal_P=None, terminal_eps=1.,
                 terminal_cost_weight=1.):
        self.N = time_horizon
        self.nz = model.nz
        self.nu = model.nu
        self.ny = model.ny
        self.n_gauss = model.n_gauss_comp
        self.z = ca.MX.sym('z', self.nz, self.N)
        self.u = ca.MX.sym('u', self.nu, self.N)
        self.y = ca.MX.sym('y', self.ny, self.N)

        self.f = model.f
        self.h_mean = model.h_mean
        self.lower_bound_chance_fun = model.compute_lower_bound_prob
        self.upper_bound_chance_fun = model.compute_upper_bound_prob

        self.u_max = u_max
        self.u_min = u_min

        self.Q_z = Q_z
        # self.z_ref = np.repeat(z_ref.reshape(-1, 1), self.N, axis=1)
        if Q_u is None:
            Q_u = np.zeros((self.nu, self.nu))
        self.Q_u = Q_u
        # if u_ref is None:
        #     u_ref = np.zeros(self.nu)
        # self.u_ref = np.repeat(np.expand_dims(u_ref, axis=1), self.N, axis=1)
        self.z_ref = z_ref
        self.u_ref = u_ref

        self.y_min = y_min
        self.y_max = y_max
        self.y_min_prob = y_min_prob
        self.y_max_prob = y_max_prob
        if y_min is not None:
            self.y_min = np.repeat(np.expand_dims(y_min, axis=1), model.n_gauss_comp, axis=1)
        if y_max is not None:
            self.y_max = np.repeat(np.expand_dims(y_max, axis=1), model.n_gauss_comp, axis=1)

        self.terminal_cond = terminal_cond
        self.terminal_P = terminal_P
        self.terminal_eps = terminal_eps
        self.terminal_cost_weight = terminal_cost_weight

        self.Z_init = np.zeros((self.nz, self.N))
        self.U_init = np.zeros((self.nu, self.N - 1))

        self.monitor_sol = monitor_sol
        self.time_proc = []
        self.time_wall = []
        self.iter_count = []

        self._init_optimizer()

    def _init_optimizer(self):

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

        if self.terminal_cond and self.terminal_P is None:
            self.opti.subject_to(self.Z[:, -1] == self.z_ast)
        elif self.terminal_cond and self.terminal_P is not None:
            self.opti.subject_to((self.Z[:, -1] - self.z_ast).T @ self.par_P @ (self.Z[:, -1] - self.z_ast) <= self.par_eps)

        # Set constraints for initial value
        self.opti.subject_to(self.Z[:, 0] == self.Z_0)  # initial state

        z_pred = self.f(self.Z[:, :-1], self.U)
        self.opti.subject_to(self.Z[:, 1:] == z_pred)

        # Input constraints
        for i in range(self.nu):
            self.opti.subject_to(ca.vec(self.U[i, :]) >= self.u_min[i])
            self.opti.subject_to(ca.vec(self.U[i, :]) <= self.u_max[i])

        # Output chance constraints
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
        stage_cost = 0.
        for i in range(self.N):
            stage_cost += (self.Z[:, i] - self.z_ref).T @ self.Q_z @ (self.Z[:, i] - self.z_ref) + (self.U[:, i] - self.u_ref).T @ self.Q_u @ (self.U[:, i] - self.u_ref)
        terminal_cost = 0.
        if self.terminal_P is not None:
            terminal_cost += self.terminal_cost_weight * (self.z_ast - self.Z[:, -1]).T @ self.terminal_P @ (self.z_ast - self.Z[:, -1])
        return stage_cost + terminal_cost

    def plot_timing_data(self):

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
    def __init__(self, time_horizon, model, Q_z, Q_u, u_max, u_min, J_max, zc_reg=None, uc_reg=None, lambda_reg=1e-4,
                 y_min=None, y_max=None, y_min_prob=0., y_max_prob=0., w_var=0., monitor_sol=True):
        self.N = time_horizon
        self.nz = model.nz
        self.nu = model.nu
        self.ny = model.ny
        self.n_gauss = model.n_gauss_comp

        self.f = model.f
        self.h_mean = model.h_mean
        self.h_std = model.h_std
        self.lower_bound_chance_fun = model.compute_lower_bound_prob
        self.upper_bound_chance_fun = model.compute_upper_bound_prob

        self.u_max = u_max
        self.u_min = u_min

        self.lambda_reg = lambda_reg
        if zc_reg is None:
            self.z_reg_center = np.zeros((self.nz, 1))
        else:
            self.z_reg_center = zc_reg.reshape(-1, 1)
        if uc_reg is None:
            self.u_reg_center = np.zeros((self.nu, 1))
        else:
            self.u_reg_center = uc_reg.reshape(-1, 1)
        self.J_max = J_max
        self.Q_z = Q_z
        self.Q_u = Q_u
        self.w_var = w_var

        self.y_min = y_min
        self.y_max = y_max
        self.y_min_prob = y_min_prob
        self.y_max_prob = y_max_prob
        if y_min is not None:
            self.y_min = np.repeat(np.expand_dims(y_min, axis=1), model.n_gauss_comp, axis=1)
        if y_max is not None:
            self.y_max = np.repeat(np.expand_dims(y_max, axis=1), model.n_gauss_comp, axis=1)

        self.Z_init = np.zeros((self.nz, self.N - 1))
        self.U_init = np.zeros((self.nu, self.N - 1))

        self.monitor_sol = monitor_sol
        self.time_proc = []
        self.time_wall = []
        self.iter_count = []

        self._init_optimizer()

    def _init_optimizer(self):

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

        # artificial reference constraints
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
        cost = 0
        for i in range(self.N):
            dz = self.Z[:, i] - self.z_ref
            du = self.U[:, i] - self.u_ref
            cost += dz.T @ self.Q_z @ dz + du.T @ self.Q_u @ du
        return cost

    def _offset_cost(self):
        mean_diff = self.y_ref - self.h_mean(self.z_ref, self.u_ref)
        var_ref = self.h_std(self.z_ref, self.u_ref)** 2
        offset_cost = mean_diff.T @ mean_diff + self.w_var * (var_ref.T @ var_ref)
        offset_cost += self.lambda_reg * ((self.z_ref - self.z_reg_center).T @ (self.z_ref - self.z_reg_center) +
                                          (self.u_ref - self.u_reg_center).T @ (self.u_ref - self.u_reg_center))
        return offset_cost

    def compute_control(self, z_0, y_ref):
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
    def __init__(self, time_horizon, model, Q_z, Q_u, u_max, u_min, J_max, KL_grid_M, zc_reg=None, uc_reg=None,
                 lambda_reg=1e-4, y_min=None, y_max=None, y_min_prob=0., y_max_prob=0., monitor_sol=True):
        self.KL_grid_M = KL_grid_M
        self.pdf_vals = model.pdf_vals
        super().__init__(time_horizon=time_horizon, model=model, Q_z=Q_z, Q_u=Q_u, u_max=u_max, u_min=u_min,
                         J_max=J_max, lambda_reg=lambda_reg, y_min=y_min, y_max=y_max, y_min_prob=y_min_prob,
                         y_max_prob=y_max_prob, monitor_sol=monitor_sol, zc_reg=zc_reg, uc_reg=uc_reg)

    def _init_optimizer(self):

        self.opti = ca.Opti()

        # Declare decision variables
        self.Z = self.opti.variable(self.nz, self.N)  # meta-state trajectory
        self.U = self.opti.variable(self.nu, self.N)  # input trajectory
        self.z_ref = self.opti.variable(self.nz, 1)  # meta-state artificial reference
        self.u_ref = self.opti.variable(self.nu, 1)  # input artificial reference

        # Parameter for initial condition
        self.Z_0 = self.opti.parameter(self.nz, 1)

        # parameters for output PDF reference
        self.p_ref = self.opti.parameter(self.ny, self.KL_grid_M)
        self.y_ref = self.opti.parameter(self.ny, self.KL_grid_M)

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

        # artificial reference constraints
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
        p_hat = self.pdf_vals(self.y_ref, self.z_ref, self.u_ref)
        offset_cost = 0.
        max_log = 50  # or 20–100 depending on scaling

        for i in range(self.KL_grid_M):
            # this is only viable for the single output case, for MIMO systems this should include a product operator
            # (or implement pdf_vals fun as a probability, not a multivariate PDF)
            log_diff = ca.log(self.p_ref[:, i]) - ca.log(p_hat[:, i])
            log_diff = ca.fmin(log_diff, max_log)
            offset_cost += log_diff / self.KL_grid_M

        offset_cost += self.lambda_reg * ((self.z_ref - self.z_reg_center).T @ (self.z_ref - self.z_reg_center) +
                                          (self.u_ref - self.u_reg_center).T @ (self.u_ref - self.u_reg_center))

        return offset_cost

    def compute_control(self, z_0, y_ref, p_ref):
        self.opti.set_value(self.p_ref, p_ref)

        u_opt, J_N_val, offset_cost_val = super().compute_control(z_0, y_ref)

        return u_opt, offset_cost_val, J_N_val
