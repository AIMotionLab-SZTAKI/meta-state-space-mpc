import numpy as np
import yaml
import os
import cloudpickle
import casadi as ca


def my_softplus(x, beta=1, threshold=20):
    """
    JAX implementation of the softplus function, mirroring the pytorch implementation.
    """
    # x_safe = np.where(x * beta < threshold, x, np.ones_like(x))
    # return np.where(x * beta < threshold, 1/beta * np.log(1 + np.exp(beta * x_safe)), x)
    beta_x = beta * x
    x_safe = ca.if_else(beta_x < threshold, x, 1.0)
    soft = (1.0 / beta) * ca.log(1 + ca.exp(beta * x_safe))
    return ca.if_else(beta_x < threshold, soft, x)

def activation(x, activation=None):
    if activation == None:
        y =  x
    elif activation == 'relu':
        # y = np.maximum(np.zeros_like(a=x), x)
        y = ca.if_else(x < 0., 0. * x, x)
    elif activation == 'tanh':
        y = np.tanh(x)
    else:
        raise NotImplementedError('Further activation functions should be implemented by user!')
    return y


class MetaModel(object):
    def __init__(self, nu, ny, model_folder):
        self.nu = nu
        self.ny = ny
        with open(os.path.join(model_folder, 'hyperparameters.yaml'), 'r') as file:
            data_config = yaml.safe_load(file)
        norm_file = np.load(os.path.join(model_folder, 'norm.npz'))
        params = cloudpickle.load(open(os.path.join(model_folder, 'model_parameters.pkl'), 'rb'))
        self.n = data_config['encoder_lag']
        self.n_gauss_comp = data_config['n_gauss_comp']
        self.nz = data_config['nz']
        self.y_mean = norm_file['y_mean']
        self.y_std = norm_file['y_std']
        self.u_mean = norm_file['u_mean']
        self.u_std = norm_file['u_std']
        self.feedthrough = data_config['feedthrough']
        self.encoder_net, self.f, self.w_net, self.mu_net, self.sigma_net = self.load_nets(data_config, params)
        self.h_mean = self.compute_mean_fun(self.w_net, self.mu_net)
        self.h_std = self.compute_sigma_fun(self.w_net, self.mu_net, self.sigma_net)

    def normalize_u(self, u):
        return (u - self.u_mean) / self.u_std

    def normalize_y(self, y):
        return (y - self.y_mean) / self.y_std

    def back_scale_y(self, y_norm):
        return y_norm * self.y_std + self.y_mean

    def load_nets(self, data, params):
        def encoder_network(yu_hist, params):
            # e : (n*ny+n*nu) --> (nz)
            # e : (n*ny+n*nu) --> nx
            W = params[0]
            b = params[1]
            y_next = activation(yu_hist @ W.T + b, data['enc_activation'])
            for i in range(data['enc_hidden_layers'] - 1):
                W = params[2 * i + 2]
                b = params[2 * i + 3]
                y_next = activation(y_next @ W.T + b, data['enc_activation'])
            W = params[2 * data['enc_hidden_layers']]
            b = params[2 * data['enc_hidden_layers'] + 1]
            W_res = params[2 * data['enc_hidden_layers'] + 2]
            # output with linear activation and residual component
            y_out = y_next @ W.T + b + yu_hist @ W_res.T
            return y_out

        f_idx0 = 2 * data['enc_hidden_layers'] + 3

        def f_net(z, u, params):
            # f : (nz, nu) --> (nz)
            W = params[f_idx0]
            b = params[f_idx0 + 1]
            net_in = ca.horzcat(z.T, u.T)  # transpose for casadi
            y_next = activation(net_in @ W.T + ca.repmat(b, 1, net_in.shape[0]).T, data['f_activation'])
            for i in range(data['f_hidden_layers'] - 1):
                W = params[f_idx0 + 2 * i + 2]
                b = params[f_idx0 + 2 * i + 3]
                y_next = activation(y_next @ W.T + ca.repmat(b, 1, net_in.shape[0]).T, data['f_activation'])
            W = params[f_idx0 + 2 * data['f_hidden_layers']]
            b = params[f_idx0 + 2 * data['f_hidden_layers'] + 1]
            W_res = params[f_idx0 + 2 * data['f_hidden_layers'] + 2]
            # output with linear activation and residual component
            y_out = y_next @ W.T + ca.repmat(b, 1, net_in.shape[0]).T + net_in @ W_res.T
            return y_out.T

        w_idx0 = f_idx0 + 2 * data['f_hidden_layers'] + 3

        def w_net(z, u, params):
            # f : (nz, nu) --> (n_gauss_comp)
            W = params[w_idx0]
            b = params[w_idx0 + 1]
            if self.feedthrough:
                net_in = ca.horzcat(z, u)
            else:
                net_in = z
            y_next = activation(net_in @ W.T + ca.repmat(b, 1, net_in.shape[0]).T, data['p_activation'])
            for i in range(data['p_hidden_layers'] - 1):
                W = params[w_idx0 + 2 * i + 2]
                b = params[w_idx0 + 2 * i + 3]
                y_next = activation(y_next @ W.T + ca.repmat(b, 1, net_in.shape[0]).T, data['p_activation'])
            W = params[w_idx0 + 2 * data['p_hidden_layers']]
            b = params[w_idx0 + 2 * data['p_hidden_layers'] + 1]
            W_res = params[w_idx0 + 2 * data['p_hidden_layers'] + 2]
            # output with linear activation and residual component
            y_out = y_next @ W.T + ca.repmat(b, 1, net_in.shape[0]).T + net_in @ W_res.T

            y_out = y_out.reshape((-1, data['n_gauss_comp']))

            abs_y = ca.fabs(y_out)
            n_rows, n_cols = abs_y.size1(), abs_y.size2()
            w_max_list = [ca.mmax(abs_y[i, :]) for i in range(n_rows)]
            w_max = ca.vertcat(*w_max_list)
            w_max = ca.reshape(w_max, (n_rows, 1))

            # w_max = ca.mmax(ca.fabs(y_out), dim=1)
            wi = ca.exp(y_out - w_max) / ca.sum2(ca.exp(y_out - w_max))
            return wi  # (Nd, n_gauss)

        mu_idx0 = w_idx0 + 2 * data['p_hidden_layers'] + 3

        def mu_net(z, u, params):
            # f : (nz, nu) --> (ny, n_gauss_comp)
            W = params[mu_idx0]
            b = params[mu_idx0 + 1]
            if self.feedthrough:
                net_in = ca.horzcat(z, u)
            else:
                net_in = z
            y_next = activation(net_in @ W.T + ca.repmat(b, 1, net_in.shape[0]).T, data['p_activation'])
            for i in range(data['p_hidden_layers'] - 1):
                W = params[mu_idx0 + 2 * i + 2]
                b = params[mu_idx0 + 2 * i + 3]
                y_next = activation(y_next @ W.T + ca.repmat(b, 1, net_in.shape[0]).T, data['p_activation'])
            W = params[mu_idx0 + 2 * data['p_hidden_layers']]
            b = params[mu_idx0 + 2 * data['p_hidden_layers'] + 1]
            W_res = params[mu_idx0 + 2 * data['p_hidden_layers'] + 2]
            # output with linear activation and residual component
            y_out = y_next @ W.T + ca.repmat(b, 1, net_in.shape[0]).T + net_in @ W_res.T  # (Nd, ny*n_gauss)
            Nd = y_out.size1()
            out = []
            for i in range(Nd):
                out.append(ca.reshape(y_out[i, :], (self.ny, data['n_gauss_comp'])))
            # return y_out.reshape(-1, self.ny, data['n_gauss_comp'])  # (Nd, ny, n_gauss)
            return out  # Nd x (ny, n_gauss)

        sigma_idx0 = mu_idx0 + 2 * data['p_hidden_layers'] + 3

        def sigma_net(z, u, params):
            # f : (nz, nu) --> (ny*n_gauss_comp)
            W = params[sigma_idx0]
            b = params[sigma_idx0 + 1]
            if self.feedthrough:
                net_in = ca.horzcat(z, u)
            else:
                net_in = z
            y_next = activation(net_in @ W.T + ca.repmat(b, 1, net_in.shape[0]).T, data['p_activation'])
            for i in range(data['p_hidden_layers'] - 1):
                W = params[sigma_idx0 + 2 * i + 2]
                b = params[sigma_idx0 + 2 * i + 3]
                y_next = activation(y_next @ W.T + ca.repmat(b, 1, net_in.shape[0]).T, data['p_activation'])
            W = params[sigma_idx0 + 2 * data['p_hidden_layers']]
            b = params[sigma_idx0 + 2 * data['p_hidden_layers'] + 1]
            W_res = params[sigma_idx0 + 2 * data['p_hidden_layers'] + 2]
            # output with linear activation and residual component
            y_out = y_next @ W.T + ca.repmat(b, 1, net_in.shape[0]).T + net_in @ W_res.T  # (Nd, ny*n_gauss)
            sigma = my_softplus(y_out)  # (Nd, ny*n_gauss)
            Nd = sigma.size1()
            out = []
            for i in range(Nd):
                out.append(ca.reshape(sigma[i, :], (self.ny, data['n_gauss_comp'])) + ca.repmat(data['sigma_eps'], self.ny, data['n_gauss_comp']))
            return out  # Nd x (ny, n_gauss)

        enc = lambda hist: encoder_network(hist, params)
        f = lambda z, u: f_net(z, self.normalize_u(u), params)
        w = lambda z, u: w_net(z, self.normalize_u(u), params)
        mu = lambda z, u: mu_net(z, self.normalize_u(u), params)
        sigma = lambda z, u: sigma_net(z, self.normalize_u(u), params)
        return enc, f, w, mu, sigma

    def compute_mean_fun(self, weight_fcn, mu_fcn):
        def mean_fun(z, u):
            z_in = z.T
            # u = self.normalize_u(u).T
            u_in = u.T
            w = weight_fcn(z_in, u_in)  # (Nd, n_gauss)
            mu_vals = mu_fcn(z_in, u_in)  # Nd x (ny, n_gauss)
            Nd = w.size1()
            y_mean = []
            for i in range(Nd):
                wi = ca.repmat(w[i, :], self.ny, 1)
                y_mean.append(ca.sum2(wi * mu_vals[i]))
            # y_mean = np.sum(w * mu_vals, axis=2, keepdims=False)  # (Nd, ny)
            y_mean = ca.vertcat(*[y.T for y in y_mean])
            return self.back_scale_y(y_mean).T
        return mean_fun

    def compute_sigma_fun(self, weight_fcn, mu_fcn, std_fcn):
        def std_fun(z, u):
            z = z.T
            u = u.T
            w = weight_fcn(z, u)  # (Nd, n_gauss)
            mu_vals = mu_fcn(z, u)  # Nd x (ny, n_gauss)
            std_vals = std_fcn(z, u)  # Nd x (ny, n_gauss)
            Nd = w.size1()
            y_std = []
            for i in range(Nd):
                mean_i = ca.sum2(w[i, :] * mu_vals[i])
                var_i = ca.sum2(w[i, :] * (std_vals[i]**2 + (mu_vals[i] - mean_i)**2))
                y_std.append(var_i**0.5)
            y_std = ca.vertcat(*y_std)
            return self.back_scale_y(y_std).T
        return std_fun

    def estim_z0(self, uhist, yhist):
        uh = self.normalize_u(np.reshape(uhist.copy(), (self.n, self.nu))).reshape(-1)
        yh = self.normalize_y(np.reshape(yhist.copy(), (self.n, self.ny))).reshape(-1)
        yuhist = np.hstack((yh, uh))
        return self.encoder_net(yuhist)

    def prob(self, y, z, u):
        # computes P[y | z, u]
        # z (nz, 1)
        # u (nu, 1)
        # y (ny, N)

        z_in = z.T
        u_in = u.T
        y_in = ca.DM((y.T).reshape(-1, self.ny))  # (N, ny) --> just to make sure original y is 2-dimensional
        N = ca.DM(y_in).size1()

        w = self.w_net(z_in, u_in)  # (1, n_gauss)
        W = ca.repmat(w, self.ny, 1)  # (ny, n_gauss)
        mu_vals = self.mu_net(z_in, u_in)  # 1 x (ny, n_gauss)
        sigma_vals = self.sigma_net(z_in, u_in)  # 1 x (ny, n_gauss)

        pdf_vals = []
        for i in range(N):
            Yi = ca.repmat(self.normalize_y(y_in[i, :]), self.ny, self.n_gauss_comp)  # (ny, n_gauss)
            pi = ca.sum2(W * (1. / ca.sqrt(2. * ca.pi * sigma_vals[0] ** 2)) * ca.exp(-(Yi - mu_vals[0])**2 / (2. * sigma_vals[0]**2)))
            pdf_vals.append(pi / self.y_std)
        pdf_vals = ca.vertcat(*pdf_vals)

        return pdf_vals

    def pdf_vals(self, y, z, u):
        # computes P[y | z, u]
        # z (nz, 1)
        # u (nu, 1)
        # y (ny, N)

        z_in = z.T
        u_in = u.T
        y_in = y.T  # (N, ny)
        N = y_in.size1()

        w = self.w_net(z_in, u_in)  # (1, n_gauss)
        W = ca.repmat(w, self.ny, 1)  # (ny, n_gauss)
        mu_vals = self.mu_net(z_in, u_in)  # 1 x (ny, n_gauss)
        sigma_vals = self.sigma_net(z_in, u_in)  # 1 x (ny, n_gauss)

        pdf_vals = []
        for i in range(N):
            Yi = ca.repmat(self.normalize_y(y_in[i, :]), self.ny, self.n_gauss_comp)  # (ny, n_gauss)
            pi = ca.sum2(W * (1. / ca.sqrt(2. * ca.pi * sigma_vals[0] ** 2)) * ca.exp(-(Yi - mu_vals[0])**2 / (2. * sigma_vals[0]**2)))
            pdf_vals.append(pi / self.y_std)
        pdf_vals = ca.vertcat(*pdf_vals)

        return pdf_vals.T

    def compute_lower_bound_prob(self, lb, z_pred, u):
        # computes P[y_pred >= lb]
        # z_pred (nz, T)
        # u (nu, T)
        # lb (ny, T)

        z = z_pred.T
        u = u.T

        w = self.w_net(z, u)  # (T, n_gauss)
        mu_vals = self.mu_net(z, u)  # Nd x (ny, n_gauss)
        sigma_vals = self.sigma_net(z, u)  # Nd x (ny, n_gauss)

        T = w.size1()
        prob = []
        for i in range(T):
            zeta = (self.normalize_y(lb) - mu_vals[i]) / sigma_vals[i]  # (ny, n_gauss)
            cdf_val = 0.5 * (1 + ca.erf(zeta / ca.sqrt(2)))  # (ny, n_gauss)
            p = ca.sum2(w[i, :] * cdf_val)  # (ny,)
            prob.append(p)
        prob = ca.vertcat(*prob)

        # means = self.h_mean(z_pred, u)  # (ny, T)
        # stds = self.h_std(z_pred, u)  # (ny, T)
        #
        # xi = (self.normalize_y(lb) - means) / (stds * ca.sqrt(2))
        # prob = 0.5 * (1 + ca.erf(xi))  # (ny, T) --> this computes P[y_pred <= lb]

        return 1 - prob

    def compute_upper_bound_prob(self, ub, z_pred, u):
        # computes P[y_pred <= ub]
        # z_pred (nz, T)
        # u (nu, T)
        # lb (ny, T)

        z = z_pred.T
        u = u.T

        w = self.w_net(z, u)  # (T, n_gauss)
        mu_vals = self.mu_net(z, u)  # Nd x (ny, n_gauss)
        sigma_vals = self.sigma_net(z, u)  # Nd x (ny, n_gauss)

        T = w.size1()
        prob = []
        for i in range(T):
            zeta = (self.normalize_y(ub) - mu_vals[i]) / sigma_vals[i]  # (ny, n_gauss)
            cdf_val = 0.5 * (1 + ca.erf(zeta / ca.sqrt(2)))  # (ny, n_gauss)
            p = ca.sum2(w[i, :] * cdf_val)  # (ny,)
            prob.append(p)
        prob = ca.vertcat(*prob)
        return prob

    def compute_upper_bound_prob_pandemic(self, ub, z_pred, u):
        # computes P[y_pred <= ub]
        # z_pred (nz, T)
        # u (nu, T)
        # lb (ny, T)

        z = z_pred.T
        u = u.T

        w = self.w_net(z, u)  # (T, n_gauss)
        mu_vals = self.mu_net(z, u)  # Nd x (ny, n_gauss)
        sigma_vals = self.sigma_net(z, u)  # Nd x (ny, n_gauss)

        T = w.size1()
        prob = []
        for i in range(T):
            zeta = (self.normalize_y(ub) - mu_vals[i]) / sigma_vals[i]  # (ny, n_gauss)
            cdf_val = 0.5 * (1 + ca.erf(zeta[0, :] / ca.sqrt(2)))  # (ny, n_gauss)
            p = ca.sum2(w[i, :] * cdf_val)  # (ny,)
            prob.append(p)
        prob = ca.vertcat(*prob)
        return prob
