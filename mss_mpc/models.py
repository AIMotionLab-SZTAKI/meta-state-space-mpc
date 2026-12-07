import numpy as np
import yaml
import os
import cloudpickle
import casadi as ca


def my_softplus(x, beta=1, threshold=20):
    """
    CasADi implementation of the softplus function, mirroring the pytorch implementation.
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
    """
    CasADi implementation of a trained meta-state-space model with Gaussian mixture outputs.

    The model consists of

    - an encoder ``z_0 = e(y_{-n..-1}, u_{-n..-1})`` estimating the meta-state from the last ``n`` outputs/inputs,
    - the meta-state transition ``z_{k+1} = f(z_k, u_k)``,
    - an output map giving, for every meta-state (and input, if ``feedthrough``), a Gaussian mixture
      ``p(y | z, u) = sum_j w_j(z, u) N(y; mu_j(z, u), sigma_j(z, u)^2)`` with ``n_gauss_comp`` components.

    All networks are MLPs with a linear residual connection from input to output; their weights are loaded from a
    model folder and re-implemented with CasADi operations, so every function can be used both numerically and
    symbolically inside an MPC problem.

    Normalization: the networks work on normalized signals. Inputs ``u`` passed to the public functions (``f``,
    ``w_net``, ``mu_net``, ``sigma_net``, ``h_mean``, ``h_std``, ...) are in physical units and normalized
    internally. ``mu_net`` / ``sigma_net`` return normalized output quantities, whereas ``h_mean``, ``h_std``,
    ``prob`` and ``pdf_vals`` work in physical output units. The meta-state ``z`` has no physical scaling.

    Parameters
    ----------
    nu : int
        Number of inputs.
    ny : int
        Number of outputs.
    model_folder : str
        Folder containing ``hyperparameters.yaml`` (network architecture), ``norm.npz`` (normalization
        statistics ``u_mean``, ``u_std``, ``y_mean``, ``y_std``) and ``model_parameters.pkl`` (flat list of
        network weights and biases).

    Attributes
    ----------
    n : int
        Encoder lag (length of the input/output history required by `estim_z0`).
    nz : int
        Meta-state dimension.
    n_gauss_comp : int
        Number of Gaussian mixture components of the output distribution.
    feedthrough : bool
        Whether the output distribution depends directly on the input ``u``.
    encoder_net : callable
        ``encoder_net(yu_hist) -> z_0`` on a normalized, flattened history (use `estim_z0` instead).
    f : callable
        ``f(z, u) -> z_next`` with ``z`` of shape (nz, T) and ``u`` of shape (nu, T); returns (nz, T).
    w_net, mu_net, sigma_net : callable
        Mixture weights / means / stds, see `load_nets`. Note: these take *row-wise* inputs, i.e. ``z`` of
        shape (T, nz) and ``u`` of shape (T, nu).
    h_mean : callable
        ``h_mean(z, u) -> y_mean`` with ``z`` (nz, T), ``u`` (nu, T); returns the output mean (ny, T).
    h_std : callable
        ``h_std(z, u) -> y_std`` with ``z`` (nz, T), ``u`` (nu, T); returns the output std (ny, T).
    """

    def __init__(self, nu, ny, model_folder):
        self.nu = nu
        self.ny = ny
        # load architecture, normalization statistics and trained weights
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
        # build the network functions and the derived output mean / std functions
        self.encoder_net, self.f, self.w_net, self.mu_net, self.sigma_net = self.load_nets(data_config, params)
        self.h_mean = self.compute_mean_fun(self.w_net, self.mu_net)
        self.h_std = self.compute_sigma_fun(self.w_net, self.mu_net, self.sigma_net)

    def normalize_u(self, u):
        """Normalize inputs with the training statistics: ``(u - u_mean) / u_std``."""
        return (u - self.u_mean) / self.u_std

    def normalize_y(self, y):
        """Normalize outputs with the training statistics: ``(y - y_mean) / y_std``."""
        return (y - self.y_mean) / self.y_std

    def back_scale_y(self, y_norm):
        """Map normalized outputs back to physical units: ``y_norm * y_std + y_mean``."""
        return y_norm * self.y_std + self.y_mean

    def load_nets(self, data, params):
        """
        Build CasADi-compatible functions for all sub-networks from the flat weight list.

        Every network is an MLP ``x -> act(W_1 x + b_1) -> ... -> W_L h + b_L + W_res x`` (linear output layer plus
        a linear residual connection from the input). The weight list ``params`` stores, for each network in the
        order encoder, f, w, mu, sigma: ``[W_1, b_1, ..., W_L, b_L, W_res]`` (``2 * hidden_layers + 3`` entries).

        Parameters
        ----------
        data : dict
            Hyperparameters (``enc_/f_/p_hidden_layers``, ``enc_/f_/p_activation``, ``n_gauss_comp``,
            ``sigma_eps``, ...).
        params : list of np.ndarray
            Flat list of trained weights (PyTorch convention: ``W`` of shape (out, in)).

        Returns
        -------
        enc : callable
            ``enc(yu_hist)`` -> meta-state ``z_0``; ``yu_hist`` is the normalized, flattened history
            ``[y_hist, u_hist]``.
        f : callable
            ``f(z, u)`` with ``z`` (nz, T), ``u`` (nu, T) in physical units -> next meta-states (nz, T).
        w : callable
            ``w(z, u)`` with ``z`` (T, nz), ``u`` (T, nu) -> mixture weights (T, n_gauss) (softmax, rows sum to 1).
        mu : callable
            ``mu(z, u)`` with ``z`` (T, nz), ``u`` (T, nu) -> list of T normalized component means (ny, n_gauss).
        sigma : callable
            ``sigma(z, u)`` with ``z`` (T, nz), ``u`` (T, nu) -> list of T normalized component stds
            (ny, n_gauss), made positive by softplus plus ``sigma_eps``.
        """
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

        # index of the first f-network parameter in the flat list
        f_idx0 = 2 * data['enc_hidden_layers'] + 3

        def f_net(z, u, params):
            # f : (nz, nu) --> (nz)
            # z: (nz, T), u: (nu, T) normalized; evaluated row-wise on the (T, nz+nu) stacked input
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

        # index of the first mixture-weight-network parameter
        w_idx0 = f_idx0 + 2 * data['f_hidden_layers'] + 3

        def w_net(z, u, params):
            # f : (nz, nu) --> (n_gauss_comp)
            # z: (T, nz), u: (T, nu) normalized (row-wise inputs)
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

            # numerically stable softmax over the mixture components (shift by the row-wise max |logit|)
            abs_y = ca.fabs(y_out)
            n_rows, n_cols = abs_y.size1(), abs_y.size2()
            w_max_list = [ca.mmax(abs_y[i, :]) for i in range(n_rows)]
            w_max = ca.vertcat(*w_max_list)
            w_max = ca.reshape(w_max, (n_rows, 1))

            # w_max = ca.mmax(ca.fabs(y_out), dim=1)
            wi = ca.exp(y_out - w_max) / ca.sum2(ca.exp(y_out - w_max))
            return wi  # (Nd, n_gauss)

        # index of the first component-mean-network parameter
        mu_idx0 = w_idx0 + 2 * data['p_hidden_layers'] + 3

        def mu_net(z, u, params):
            # f : (nz, nu) --> (ny, n_gauss_comp)
            # z: (T, nz), u: (T, nu) normalized (row-wise inputs); returns normalized means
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
            # CasADi has no 3D arrays: return one (ny, n_gauss) matrix per sample
            Nd = y_out.size1()
            out = []
            for i in range(Nd):
                out.append(ca.reshape(y_out[i, :], (self.ny, data['n_gauss_comp'])))
            # return y_out.reshape(-1, self.ny, data['n_gauss_comp'])  # (Nd, ny, n_gauss)
            return out  # Nd x (ny, n_gauss)

        # index of the first component-std-network parameter
        sigma_idx0 = mu_idx0 + 2 * data['p_hidden_layers'] + 3

        def sigma_net(z, u, params):
            # f : (nz, nu) --> (ny*n_gauss_comp)
            # z: (T, nz), u: (T, nu) normalized (row-wise inputs); returns normalized stds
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
            # one (ny, n_gauss) matrix per sample; sigma_eps keeps the stds bounded away from zero
            Nd = sigma.size1()
            out = []
            for i in range(Nd):
                out.append(ca.reshape(sigma[i, :], (self.ny, data['n_gauss_comp'])) + ca.repmat(data['sigma_eps'], self.ny, data['n_gauss_comp']))
            return out  # Nd x (ny, n_gauss)

        # bind the weights and normalize the (physical) input before it enters the networks
        enc = lambda hist: encoder_network(hist, params)
        f = lambda z, u: f_net(z, self.normalize_u(u), params)
        w = lambda z, u: w_net(z, self.normalize_u(u), params)
        mu = lambda z, u: mu_net(z, self.normalize_u(u), params)
        sigma = lambda z, u: sigma_net(z, self.normalize_u(u), params)
        return enc, f, w, mu, sigma

    def compute_mean_fun(self, weight_fcn, mu_fcn):
        """
        Create the output mean function ``h_mean``.

        Parameters
        ----------
        weight_fcn : callable
            Mixture weight function (``w_net``).
        mu_fcn : callable
            Component mean function (``mu_net``).

        Returns
        -------
        callable
            ``mean_fun(z, u)`` with ``z`` (nz, T), ``u`` (nu, T) in physical units, returning the mixture mean
            ``sum_j w_j mu_j`` in physical output units, shape (ny, T).
        """
        def mean_fun(z, u):
            z_in = z.T
            # u = self.normalize_u(u).T
            u_in = u.T  # normalization happens inside weight_fcn / mu_fcn
            w = weight_fcn(z_in, u_in)  # (Nd, n_gauss)
            mu_vals = mu_fcn(z_in, u_in)  # Nd x (ny, n_gauss)
            Nd = w.size1()
            y_mean = []
            for i in range(Nd):
                # weighted sum of the component means
                wi = ca.repmat(w[i, :], self.ny, 1)
                y_mean.append(ca.sum2(wi * mu_vals[i]))
            # y_mean = np.sum(w * mu_vals, axis=2, keepdims=False)  # (Nd, ny)
            y_mean = ca.vertcat(*[y.T for y in y_mean])
            return self.back_scale_y(y_mean).T
        return mean_fun

    def compute_sigma_fun(self, weight_fcn, mu_fcn, std_fcn):
        """
        Create the output standard deviation function ``h_std``.

        Uses the law of total variance for a Gaussian mixture:
        ``Var[y] = sum_j w_j (sigma_j^2 + (mu_j - E[y])^2)``.

        Parameters
        ----------
        weight_fcn : callable
            Mixture weight function (``w_net``).
        mu_fcn : callable
            Component mean function (``mu_net``).
        std_fcn : callable
            Component std function (``sigma_net``).

        Returns
        -------
        callable
            ``std_fun(z, u)`` with ``z`` (nz, T), ``u`` (nu, T) in physical units, returning the output standard
            deviation in physical output units, shape (ny, T).
        """
        def std_fun(z, u):
            z = z.T
            u = u.T
            w = weight_fcn(z, u)  # (Nd, n_gauss)
            mu_vals = mu_fcn(z, u)  # Nd x (ny, n_gauss)
            std_vals = std_fcn(z, u)  # Nd x (ny, n_gauss)
            Nd = w.size1()
            y_std = []
            for i in range(Nd):
                # mixture mean and total variance (within-component + between-component spread)
                mean_i = ca.sum2(w[i, :] * mu_vals[i])
                var_i = ca.sum2(w[i, :] * (std_vals[i]**2 + (mu_vals[i] - mean_i)**2))
                y_std.append(var_i**0.5)
            y_std = ca.vertcat(*y_std)
            # a standard deviation is only scaled (not shifted) when mapping back to physical units
            return (y_std * self.y_std).T
        return std_fun

    def estim_z0(self, uhist, yhist):
        """
        Estimate the current meta-state from past inputs and outputs with the encoder.

        Parameters
        ----------
        uhist : np.ndarray
            Last ``n`` inputs (oldest first), ``n * nu`` elements, physical units.
        yhist : np.ndarray
            Last ``n`` outputs (oldest first), ``n * ny`` elements, physical units.

        Returns
        -------
        np.ndarray, shape (nz,)
            Estimated meta-state.
        """
        # normalize and flatten the histories, then stack as [y_hist, u_hist] (encoder input ordering)
        uh = self.normalize_u(np.reshape(uhist.copy(), (self.n, self.nu))).reshape(-1)
        yh = self.normalize_y(np.reshape(yhist.copy(), (self.n, self.ny))).reshape(-1)
        yuhist = np.hstack((yh, uh))
        return self.encoder_net(yuhist)

    def prob(self, y, z, u):
        """
        Evaluate the predicted output PDF ``p(y | z, u)`` at numerical points ``y``.

        Same as `pdf_vals`, but ``y`` must be numerical (converted to ``casadi.DM``) and the result is
        returned as a column.

        Parameters
        ----------
        y : np.ndarray, shape (ny, N)
            Output values (physical units) at which the PDF is evaluated.
        z : shape (nz, 1)
            Meta-state.
        u : shape (nu, 1)
            Input (physical units).

        Returns
        -------
        casadi.DM / casadi.MX, shape (N, 1) for ny = 1
            PDF values in physical output units (i.e. divided by ``y_std``).
        """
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
            # Gaussian mixture density in normalized space, then change of variables to physical units (/ y_std)
            Yi = ca.repmat(self.normalize_y(y_in[i, :]), self.ny, self.n_gauss_comp)  # (ny, n_gauss)
            pi = ca.sum2(W * (1. / ca.sqrt(2. * ca.pi * sigma_vals[0] ** 2)) * ca.exp(-(Yi - mu_vals[0])**2 / (2. * sigma_vals[0]**2)))
            pdf_vals.append(pi / self.y_std)
        pdf_vals = ca.vertcat(*pdf_vals)

        return pdf_vals

    def pdf_vals(self, y, z, u):
        """
        Evaluate the predicted output PDF ``p(y | z, u)`` at the points ``y`` (CasADi-symbolic compatible).

        Used by `mss_mpc.control.DistributionTrackingMetaMPC` for the KL offset cost. Each output channel is
        evaluated with its marginal mixture density, i.e. this is only a proper PDF in the single-output case.

        Parameters
        ----------
        y : casadi.MX / DM, shape (ny, N)
            Output values (physical units) at which the PDF is evaluated.
        z : shape (nz, 1)
            Meta-state.
        u : shape (nu, 1)
            Input (physical units).

        Returns
        -------
        casadi.MX / DM, shape (1, N) for ny = 1
            PDF values in physical output units (i.e. divided by ``y_std``).
        """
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
            # Gaussian mixture density in normalized space, then change of variables to physical units (/ y_std)
            Yi = ca.repmat(self.normalize_y(y_in[i, :]), self.ny, self.n_gauss_comp)  # (ny, n_gauss)
            pi = ca.sum2(W * (1. / ca.sqrt(2. * ca.pi * sigma_vals[0] ** 2)) * ca.exp(-(Yi - mu_vals[0])**2 / (2. * sigma_vals[0]**2)))
            pdf_vals.append(pi / self.y_std)
        pdf_vals = ca.vertcat(*pdf_vals)

        return pdf_vals.T

    def compute_lower_bound_prob(self, lb, z_pred, u):
        """
        Probability that the predicted output satisfies a lower bound, ``P[y_k >= lb]``, along a trajectory.

        Computed exactly from the Gaussian mixture CDF: ``1 - sum_j w_j Phi((lb - mu_j) / sigma_j)``.

        Parameters
        ----------
        lb : np.ndarray, shape (ny, n_gauss)
            Lower bound in physical units, repeated for every mixture component (as prepared by the controllers).
        z_pred : shape (nz, T)
            Meta-state trajectory.
        u : shape (nu, T)
            Input trajectory (physical units).

        Returns
        -------
        casadi.MX / DM, shape (T, 1) for ny = 1
            Probability of satisfying the bound at each time step.
        """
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
            # mixture CDF at the (normalized) bound: P[y_i <= lb]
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

        # complement: P[y_i >= lb]
        return 1 - prob

    def compute_upper_bound_prob(self, ub, z_pred, u):
        """
        Probability that the predicted output satisfies an upper bound, ``P[y_k <= ub]``, along a trajectory.

        Computed exactly from the Gaussian mixture CDF: ``sum_j w_j Phi((ub - mu_j) / sigma_j)``.

        Parameters
        ----------
        ub : np.ndarray, shape (ny, n_gauss)
            Upper bound in physical units, repeated for every mixture component (as prepared by the controllers).
        z_pred : shape (nz, T)
            Meta-state trajectory.
        u : shape (nu, T)
            Input trajectory (physical units).

        Returns
        -------
        casadi.MX / DM, shape (T, 1) for ny = 1
            Probability of satisfying the bound at each time step.
        """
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
            # mixture CDF at the (normalized) bound
            zeta = (self.normalize_y(ub) - mu_vals[i]) / sigma_vals[i]  # (ny, n_gauss)
            cdf_val = 0.5 * (1 + ca.erf(zeta / ca.sqrt(2)))  # (ny, n_gauss)
            p = ca.sum2(w[i, :] * cdf_val)  # (ny,)
            prob.append(p)
        prob = ca.vertcat(*prob)
        return prob
