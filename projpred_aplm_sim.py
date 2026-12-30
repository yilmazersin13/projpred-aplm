import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import os
import time
import warnings
import numpy as np
from joblib import Parallel, delayed
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from sklearn.linear_model import LassoCV, Lasso, RidgeCV
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)


# 1. Orthogonal cubic B-spline basis (strictly training-only knots and scaling)
def make_basis(X_tr, X_te, K=4):
    n_tr, p = X_tr.shape
    n_te = X_te.shape[0]
    lin_tr = np.zeros((n_tr, p))
    lin_te = np.zeros((n_te, p))
    nl_tr, nl_te, stats = [], [], []

    for j in range(p):
        mu = X_tr[:, j].mean()
        sd = X_tr[:, j].std() + 1e-8
        xtr = (X_tr[:, j] - mu) / sd
        xte = (X_te[:, j] - mu) / sd
        lin_tr[:, j] = xtr
        lin_te[:, j] = xte

        deg = 3
        n_int = max(1, (K + 2) - deg - 1)
        qs = np.linspace(0, 1, n_int + 2)[1:-1]
        lo = float(xtr.min()) - 0.1
        hi = float(xtr.max()) + 0.1
        int_knots = np.quantile(xtr, qs)
        knots = np.concatenate([np.repeat(lo, deg + 1), int_knots, np.repeat(hi, deg + 1)])

        xte_clip = np.clip(xte, lo + 1e-6, hi - 1e-6)
        Btr_raw = BSpline.design_matrix(xtr, knots, deg).toarray()
        Bte_raw = BSpline.design_matrix(xte_clip, knots, deg).toarray()

        U_tr = np.column_stack([np.ones(n_tr), xtr])
        P_coef, _, _, _ = np.linalg.lstsq(U_tr, Btr_raw, rcond=None)
        Btr_orth = Btr_raw - U_tr @ P_coef
        U_te = np.column_stack([np.ones(n_te), xte])
        Bte_orth = Bte_raw - U_te @ P_coef

        _, s, vt = np.linalg.svd(Btr_orth, full_matrices=False)
        k_use = min(K, int(np.sum(s > 1e-6)))
        V = vt[:k_use].T / (s[:k_use] / np.sqrt(n_tr))
        Btr_k = Btr_orth @ V
        Bte_k = Bte_orth @ V
        if k_use < K:
            Btr_k = np.pad(Btr_k, ((0, 0), (0, K - k_use)))
            Bte_k = np.pad(Bte_k, ((0, 0), (0, K - k_use)))
        nl_tr.append(Btr_k)
        nl_te.append(Bte_k)
        stats.append((mu, sd, knots, deg, P_coef, V, k_use))

    return np.hstack([lin_tr] + nl_tr), np.hstack([lin_te] + nl_te), stats


# 2. Collapsed-scale Regularized Horseshoe + Group Horseshoe MCMC (exact O(n^2 D))
def _logp_local(log_s, sq_norm, d_dim, tau2, sigma2, c2):
    s2 = np.exp(2.0 * log_s)
    s2_tilde = (c2 * s2) / (c2 + tau2 * s2)
    var = np.maximum(sigma2 * tau2 * s2_tilde, 1e-12)
    return -0.5 * d_dim * np.log(var) - 0.5 * sq_norm / var + log_s - np.log(1.0 + s2)


def _log_prior_logtau(log_t, tau0):
    t2 = np.exp(2.0 * log_t)
    return log_t - np.log(1.0 + t2 / (tau0 ** 2))


def _log_marg_lik_from_A(A, yc, a0, b0):
    c_fac = cho_factor(A, lower=True, check_finite=False)
    logdet = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
    Ainv_yc = cho_solve(c_fac, yc, check_finite=False)
    quad = float(np.dot(yc, Ainv_yc))
    ll = -0.5 * logdet - (a0 + 0.5 * len(yc)) * np.log(max(b0 + 0.5 * quad, 1e-12))
    return ll, c_fac, quad


def fit_horseshoe_aplm(Z, y, p, K, n_iter=3000, burn=1200, c2=4.0, seed=0, return_chain=False):
    """Single chain of exact collapsed-scale MH-within-Gibbs for regularized horseshoe APLM."""
    rng = np.random.default_rng(seed)
    n, D = Z.shape
    Z_lin = Z[:, :p]
    Z_nl = Z[:, p:]
    y_mean = float(y.mean())
    yc = y - y_mean
    s2_y = float(np.var(yc) + 1e-4)

    a0 = 2.0
    b0 = 0.125 * s2_y

    # Piironen-Vehtari group-level global scale prior
    tau0_lin = min(0.5, (5.0 / max(p - 5, 1)) / np.sqrt(n))
    tau0_nl = min(0.5, (5.0 / max(p - 5, 1)) / np.sqrt(n))

    log_tau_lin = float(np.log(max(tau0_lin, 0.05))) + rng.normal(0.0, 0.5)
    log_tau_nl = float(np.log(max(tau0_nl, 0.05))) + rng.normal(0.0, 0.5)
    log_lam = rng.normal(0.0, 0.5, size=p)
    log_eta = rng.normal(0.0, 0.5, size=p)

    step_tl = 0.5
    step_tn = 0.5

    theta_sum = np.zeros(D)
    mu_sq_sum = np.zeros(n)
    sig2_sum = 0.0
    n_keep = n_iter - burn
    sig2_trace = np.zeros(n_keep) if return_chain else None
    mu_trace = np.zeros(n_keep) if return_chain else None

    eye_n = np.eye(n)

    def d_lin_vec(ltl, lam2):
        tl2 = float(np.exp(2.0 * ltl))
        return np.clip(tl2 * (c2 * lam2) / (c2 + tl2 * lam2), 1e-9, 1e2)

    def d_nl_vec(ltn, eta2):
        tn2 = float(np.exp(2.0 * ltn))
        return np.clip(np.repeat(tn2 * (c2 * eta2) / (c2 + tn2 * eta2), K), 1e-9, 1e2)

    for it in range(n_iter):
        lam2 = np.exp(2.0 * log_lam)
        eta2 = np.exp(2.0 * log_eta)

        dl = d_lin_vec(log_tau_lin, lam2)
        dn = d_nl_vec(log_tau_nl, eta2)
        A_lin = (Z_lin * dl[None, :]) @ Z_lin.T
        A_nl = (Z_nl * dn[None, :]) @ Z_nl.T
        ll_cur, c_fac, quad = _log_marg_lik_from_A(eye_n + A_lin + A_nl, yc, a0, b0)

        # 1a. Collapsed MH for log_tau_lin (integrates out theta and sigma2)
        prop_tl = log_tau_lin + rng.normal(0.0, step_tl)
        dl_p = d_lin_vec(prop_tl, lam2)
        A_lin_p = (Z_lin * dl_p[None, :]) @ Z_lin.T
        ll_p, cf_p, q_p = _log_marg_lik_from_A(eye_n + A_lin_p + A_nl, yc, a0, b0)
        acc_tl = np.log(rng.random()) < (
            ll_p + _log_prior_logtau(prop_tl, tau0_lin)
            - ll_cur - _log_prior_logtau(log_tau_lin, tau0_lin)
        )
        if acc_tl:
            log_tau_lin, dl, A_lin, ll_cur, c_fac, quad = float(prop_tl), dl_p, A_lin_p, ll_p, cf_p, q_p
        if it < burn:
            step_tl = float(np.clip(step_tl * np.exp(0.05 * (float(acc_tl) - 0.35)), 0.05, 2.5))

        # 1b. Collapsed MH for log_tau_nl (integrates out theta and sigma2)
        prop_tn = log_tau_nl + rng.normal(0.0, step_tn)
        dn_p = d_nl_vec(prop_tn, eta2)
        A_nl_p = (Z_nl * dn_p[None, :]) @ Z_nl.T
        ll_p, cf_p, q_p = _log_marg_lik_from_A(eye_n + A_lin + A_nl_p, yc, a0, b0)
        acc_tn = np.log(rng.random()) < (
            ll_p + _log_prior_logtau(prop_tn, tau0_nl)
            - ll_cur - _log_prior_logtau(log_tau_nl, tau0_nl)
        )
        if acc_tn:
            log_tau_nl, dn, A_nl, ll_cur, c_fac, quad = float(prop_tn), dn_p, A_nl_p, ll_p, cf_p, q_p
        if it < burn:
            step_tn = float(np.clip(step_tn * np.exp(0.05 * (float(acc_tn) - 0.35)), 0.05, 2.5))

        # 2. Exact collapsed draw: sigma2 | yc, D
        D_diag = np.concatenate([dl, dn])
        sigma2 = 1.0 / rng.gamma(a0 + 0.5 * n, 1.0 / max(b0 + 0.5 * quad, 1e-8))
        sig = np.sqrt(sigma2)

        # 3. Exact O(n^2 D) draw: theta | yc, D, sigma2 (Bhattacharya et al., 2016)
        u = rng.standard_normal(D) * (sig * np.sqrt(D_diag))
        v = Z @ u + rng.standard_normal(n) * sig
        w = cho_solve(c_fac, yc - v, check_finite=False)
        theta = u + D_diag * (Z.T @ w)

        b_sq = theta[:p] ** 2
        g_sq = np.sum(theta[p:].reshape(p, K) ** 2, axis=1)

        # 4. Two-scale symmetric MH for local scales (breaks funnel trapping)
        tau_lin2 = float(np.exp(2.0 * log_tau_lin))
        tau_nl2 = float(np.exp(2.0 * log_tau_nl))
        for step_s in (0.8, 2.5, 0.8):
            prop_lam = log_lam + rng.normal(0.0, step_s, size=p)
            acc = np.log(rng.random(p)) < (
                _logp_local(prop_lam, b_sq, 1, tau_lin2, sigma2, c2)
                - _logp_local(log_lam, b_sq, 1, tau_lin2, sigma2, c2)
            )
            log_lam = np.where(acc, prop_lam, log_lam)

            prop_eta = log_eta + rng.normal(0.0, step_s * 0.8, size=p)
            acc = np.log(rng.random(p)) < (
                _logp_local(prop_eta, g_sq, K, tau_nl2, sigma2, c2)
                - _logp_local(log_eta, g_sq, K, tau_nl2, sigma2, c2)
            )
            log_eta = np.where(acc, prop_eta, log_eta)

        if it >= burn:
            mu_draw = Z @ theta
            idx = it - burn
            theta_sum += theta
            mu_sq_sum += mu_draw ** 2
            sig2_sum += sigma2
            if return_chain:
                sig2_trace[idx] = sigma2
                mu_trace[idx] = float(np.sqrt(np.mean(mu_draw ** 2)))

    theta_mean = theta_sum / n_keep
    mu_c = Z @ theta_mean
    v_epi = float(np.mean(np.maximum(0.0, mu_sq_sum / n_keep - mu_c ** 2)))
    sig2_mean = float(sig2_sum / n_keep)
    v_pred_ref = sig2_mean + v_epi
    mu_ref = y_mean + mu_c
    if return_chain:
        return mu_ref, theta_mean, y_mean, v_pred_ref, sig2_trace, mu_trace, sig2_mean, mu_sq_sum / n_keep
    return mu_ref, theta_mean, y_mean, v_pred_ref


def fit_horseshoe_pooled(Z, y, p, K, n_iter=3000, burn=1200, c2=4.0, seed=0):
    """Runs two independent chains, pools posterior draws, and computes split-Rhat and ESS."""
    c1 = fit_horseshoe_aplm(Z, y, p, K, n_iter=n_iter, burn=burn, c2=c2, seed=seed, return_chain=True)
    c2_res = fit_horseshoe_aplm(Z, y, p, K, n_iter=n_iter, burn=burn, c2=c2, seed=seed + 7777, return_chain=True)

    r_s, e_s = split_rhat_ess([c1[4], c2_res[4]])
    r_m, e_m = split_rhat_ess([c1[5], c2_res[5]])

    y_mean = c1[2]
    theta_pool = 0.5 * (c1[1] + c2_res[1])
    mu_c_pool = Z @ theta_pool
    mu_sq_pool = 0.5 * (c1[7] + c2_res[7])
    sig2_pool = 0.5 * (c1[6] + c2_res[6])
    v_epi_pool = float(np.mean(np.maximum(0.0, mu_sq_pool - mu_c_pool ** 2)))
    v_pred_pool = sig2_pool + v_epi_pool
    mu_ref_pool = y_mean + mu_c_pool

    diag = {"rhat_sig2": r_s, "ess_sig2": e_s, "rhat_mu": r_m, "ess_mu": e_m}
    return mu_ref_pool, theta_pool, y_mean, v_pred_pool, diag


def split_rhat_ess(chains):
    splits = []
    for ch in chains:
        h = len(ch) // 2
        splits.extend([ch[:h], ch[h : 2 * h]])
    arr = np.vstack(splits)
    _, n = arr.shape
    B = n * np.var(arr.mean(axis=1), ddof=1)
    W = np.mean(np.var(arr, axis=1, ddof=1))
    rhat = float(np.sqrt((((n - 1.0) / n) * W + (1.0 / n) * B) / max(W, 1e-12)))
    ess_list = []
    for ch in chains:
        c = ch - ch.mean()
        v = np.dot(c, c) / len(c)
        if v < 1e-12:
            ess_list.append(float(len(c)))
            continue
        rho_sum = 0.0
        for lag in range(1, min(len(c) // 2, 100)):
            rk = np.dot(c[:-lag], c[lag:]) / (len(c) * v)
            if rk <= 0:
                break
            rho_sum += rk
        ess_list.append(len(c) / (1.0 + 2.0 * rho_sum))
    return rhat, float(np.sum(ess_list))


# 3. Converged competitors with KKT checks + published SpAM baseline (Ravikumar et al., 2009)
def estimate_lipschitz(Z):
    n, D = Z.shape
    v = np.ones(D) / np.sqrt(D)
    for _ in range(15):
        v = Z.T @ (Z @ v)
        L = np.linalg.norm(v)
        if L > 0:
            v /= L
    return L / n + 1e-8


def _prox_hgl(u, p, K, step_lam, w_nl):
    u_lin = u[:p]
    u_nl = u[p:].reshape(p, K)
    nl_norms = np.linalg.norm(u_nl, axis=1)
    g_tilde = u_nl * np.maximum(0.0, 1.0 - (step_lam * w_nl) / (nl_norms + 1e-12))[:, None]
    comb_norms = np.sqrt(u_lin ** 2 + np.sum(g_tilde ** 2, axis=1))
    comb_shrink = np.maximum(0.0, 1.0 - step_lam / (comb_norms + 1e-12))
    return np.concatenate([u_lin * comb_shrink, (g_tilde * comb_shrink[:, None]).ravel()])


def _prox_spam(u, p, K, step_lam):
    u_lin = u[:p]
    u_nl = u[p:].reshape(p, K)
    norms = np.sqrt(u_lin ** 2 + np.sum(u_nl ** 2, axis=1))
    shrink = np.maximum(0.0, 1.0 - step_lam / (norms + 1e-12))
    return np.concatenate([u_lin * shrink, (u_nl * shrink[:, None]).ravel()])


def hier_group_lasso_fit(Z, y, p, K, lam, L_lip, max_iter=3000, tol=1e-6, w_nl=1.2, theta_init=None, check_kkt=False):
    n, D = Z.shape
    yc = y - y.mean()
    step = 1.0 / L_lip
    theta = np.zeros(D) if theta_init is None else theta_init.copy()
    z_acc = theta.copy()
    t_acc = 1.0
    for it in range(max_iter):
        grad = (Z.T @ (Z @ z_acc - yc)) / n
        theta_new = _prox_hgl(z_acc - step * grad, p, K, step * lam, w_nl)

        diff = theta_new - theta
        if np.dot(z_acc - theta_new, diff) > 0:
            t_acc = 1.0
            z_acc = theta_new.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_acc * t_acc))
            z_acc = theta_new + ((t_acc - 1.0) / t_next) * diff
            t_acc = t_next

        rel_change = np.linalg.norm(diff) / (np.linalg.norm(theta_new) + 1e-8)
        theta = theta_new
        if it > 5 and rel_change < tol:
            break

    if not check_kkt:
        return theta, float(y.mean())

    # Complete proximal gradient residual covering both active and inactive blocks
    grad_final = (Z.T @ (Z @ theta - yc)) / n
    theta_prox = _prox_hgl(theta - step * grad_final, p, K, step * lam, w_nl)
    pg_res = float(np.max(np.abs(theta - theta_prox)) / step)
    return theta, float(y.mean()), pg_res


def cv_hier_group_lasso(Z, y, p, K, n_folds=5, w_nl=1.2, seed=0,
                        X_raw=None, select_fn=None, p_keep=None):
    """5-fold CV for Hierarchical Group Lasso returning min-CV, 0.5-SE fits, and max proximal gradient residual."""
    n = Z.shape[0]
    yc = y - y.mean()
    g_lin = np.abs(Z[:, :p].T @ yc) / n
    g_nl = np.array([np.linalg.norm(Z[:, p + j * K : p + (j + 1) * K].T @ yc) / n for j in range(p)])
    lam_max = float(np.max(np.maximum(g_lin, g_nl / (1.0 + w_nl))))
    lams = np.geomspace(lam_max * 0.95, lam_max * 0.01, 30)

    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), n_folds)
    fold_mse = np.zeros((n_folds, len(lams)))
    for f in range(n_folds):
        val = folds[f]
        tr = np.concatenate([folds[k] for k in range(n_folds) if k != f])
        if select_fn is not None and X_raw is not None:
            X_tr_f, X_val_f = select_fn(X_raw[tr], y[tr], X_raw[val], p_keep)
            Z_tr_f, Z_val_f = make_basis(X_tr_f, X_val_f, K=K)[:2]
            p_f = X_tr_f.shape[1]
        else:
            Z_tr_f, Z_val_f, p_f = Z[tr], Z[val], p
        L_lip = estimate_lipschitz(Z_tr_f)
        th_w = None
        for li, lam in enumerate(lams):
            th, ym = hier_group_lasso_fit(Z_tr_f, y[tr], p_f, K, lam, L_lip, max_iter=1000, tol=1e-4, w_nl=w_nl, theta_init=th_w)
            th_w = th
            fold_mse[f, li] = float(np.mean((y[val] - (ym + Z_val_f @ th)) ** 2))

    mean_mse = fold_mse.mean(axis=0)
    se_mse = fold_mse.std(axis=0, ddof=1) / np.sqrt(n_folds)
    best_i = int(np.argmin(mean_mse))
    thresh_se = mean_mse[best_i] + 0.5 * se_mse[best_i]
    se_i = min(i for i, mv in enumerate(mean_mse) if mv <= thresh_se)

    L_full = estimate_lipschitz(Z)
    th_min, ym_min, pg_min = hier_group_lasso_fit(Z, y, p, K, lams[best_i], L_full, max_iter=4000, tol=1e-6, w_nl=w_nl, check_kkt=True)
    th_se, ym_se, pg_se = hier_group_lasso_fit(Z, y, p, K, lams[se_i], L_full, max_iter=4000, tol=1e-6, w_nl=w_nl, check_kkt=True)
    return (th_min, ym_min), (th_se, ym_se), max(pg_min, pg_se)


def cv_linear_lasso(X, y, n_folds=5, seed=0, X_raw=None, select_fn=None, p_keep=None):
    """5-fold CV Linear Lasso returning min-CV and 0.5-SE fits (with optional inner-fold covariate selection)."""
    if select_fn is None or X_raw is None:
        lcv = LassoCV(cv=n_folds, alphas=50, max_iter=20000, tol=1e-5, random_state=seed)
        lcv.fit(X, y)
        mean_mse = lcv.mse_path_.mean(axis=1)
        se_mse = lcv.mse_path_.std(axis=1, ddof=1) / np.sqrt(n_folds)
        best_i = int(np.argmin(mean_mse))
        thresh_se = mean_mse[best_i] + 0.5 * se_mse[best_i]
        se_i = min(i for i, mv in enumerate(mean_mse) if mv <= thresh_se)

        b_min, ym_min = lcv.coef_.copy(), float(lcv.intercept_)
        if se_i == best_i:
            b_se, ym_se = b_min.copy(), ym_min
        else:
            las_se = Lasso(alpha=float(lcv.alphas_[se_i]), max_iter=20000, tol=1e-5)
            las_se.fit(X, y)
            b_se, ym_se = las_se.coef_.copy(), float(las_se.intercept_)
        return (b_min, ym_min), (b_se, ym_se)

    n = len(y)
    yc = y - y.mean()
    alpha_max = float(np.max(np.abs(X.T @ yc)) / n)
    alphas = np.geomspace(alpha_max * 0.95, alpha_max * 1e-3, 50)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), n_folds)
    fold_mse = np.zeros((n_folds, len(alphas)))
    for f in range(n_folds):
        val = folds[f]
        tr = np.concatenate([folds[k] for k in range(n_folds) if k != f])
        X_tr_f, X_val_f = select_fn(X_raw[tr], y[tr], X_raw[val], p_keep)
        mu_f = X_tr_f.mean(axis=0, keepdims=True)
        sd_f = X_tr_f.std(axis=0, keepdims=True) + 1e-8
        X_tr_s = (X_tr_f - mu_f) / sd_f
        X_val_s = (X_val_f - mu_f) / sd_f
        for ai, a in enumerate(alphas):
            las = Lasso(alpha=float(a), max_iter=20000, tol=1e-5)
            las.fit(X_tr_s, y[tr])
            fold_mse[f, ai] = float(np.mean((y[val] - las.predict(X_val_s)) ** 2))

    mean_mse = fold_mse.mean(axis=0)
    se_mse = fold_mse.std(axis=0, ddof=1) / np.sqrt(n_folds)
    best_i = int(np.argmin(mean_mse))
    thresh_se = mean_mse[best_i] + 0.5 * se_mse[best_i]
    se_i = min(i for i, mv in enumerate(mean_mse) if mv <= thresh_se)

    las_min = Lasso(alpha=float(alphas[best_i]), max_iter=20000, tol=1e-5).fit(X, y)
    b_min, ym_min = las_min.coef_.copy(), float(las_min.intercept_)
    if se_i == best_i:
        b_se, ym_se = b_min.copy(), ym_min
    else:
        las_se = Lasso(alpha=float(alphas[se_i]), max_iter=20000, tol=1e-5).fit(X, y)
        b_se, ym_se = las_se.coef_.copy(), float(las_se.intercept_)
    return (b_min, ym_min), (b_se, ym_se)


def spam_fit(Z, y, p, K, lam, L_lip=None, max_iter=3000, tol=1e-6, theta_init=None, check_kkt=False):
    """Published baseline: SpAM (Ravikumar et al., 2009, JRSS-B) via vectorized FISTA with adaptive restart."""
    n, D = Z.shape
    yc = y - y.mean()
    if L_lip is None:
        L_lip = estimate_lipschitz(Z)
    step = 1.0 / L_lip
    theta = np.zeros(D) if theta_init is None else theta_init.copy()
    z_acc = theta.copy()
    t_acc = 1.0
    for it in range(max_iter):
        grad = (Z.T @ (Z @ z_acc - yc)) / n
        theta_new = _prox_spam(z_acc - step * grad, p, K, step * lam)

        diff = theta_new - theta
        if np.dot(z_acc - theta_new, diff) > 0:
            t_acc = 1.0
            z_acc = theta_new.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_acc * t_acc))
            z_acc = theta_new + ((t_acc - 1.0) / t_next) * diff
            t_acc = t_next

        rel_change = np.linalg.norm(diff) / (np.linalg.norm(theta_new) + 1e-8)
        theta = theta_new
        if it > 5 and rel_change < tol:
            break

    if not check_kkt:
        return theta, float(y.mean())

    # Complete proximal gradient residual covering both active and inactive blocks
    grad_final = (Z.T @ (Z @ theta - yc)) / n
    theta_prox = _prox_spam(theta - step * grad_final, p, K, step * lam)
    pg_res = float(np.max(np.abs(theta - theta_prox)) / step)
    return theta, float(y.mean()), pg_res


def cv_spam(Z, y, p, K, n_folds=5, seed=0, X_raw=None, select_fn=None, p_keep=None):
    """5-fold CV for SpAM (Ravikumar et al., 2009) returning min-CV, 0.5-SE fits, and max proximal gradient residual."""
    n = Z.shape[0]
    yc = y - y.mean()
    g_lin = (Z[:, :p].T @ yc) / n
    g_nl = np.array([np.linalg.norm(Z[:, p + j * K : p + (j + 1) * K].T @ yc) / n for j in range(p)])
    lam_max = float(np.max(np.sqrt(g_lin ** 2 + g_nl ** 2)))
    lams = np.geomspace(lam_max * 0.95, lam_max * 0.01, 30)

    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), n_folds)
    fold_mse = np.zeros((n_folds, len(lams)))
    for f in range(n_folds):
        val = folds[f]
        tr = np.concatenate([folds[k] for k in range(n_folds) if k != f])
        if select_fn is not None and X_raw is not None:
            X_tr_f, X_val_f = select_fn(X_raw[tr], y[tr], X_raw[val], p_keep)
            Z_tr_f, Z_val_f = make_basis(X_tr_f, X_val_f, K=K)[:2]
            p_f = X_tr_f.shape[1]
        else:
            Z_tr_f, Z_val_f, p_f = Z[tr], Z[val], p
        L_lip = estimate_lipschitz(Z_tr_f)
        th_w = None
        for li, lam in enumerate(lams):
            th, ym = spam_fit(Z_tr_f, y[tr], p_f, K, lam, L_lip=L_lip, max_iter=1000, tol=1e-4, theta_init=th_w)
            th_w = th
            fold_mse[f, li] = float(np.mean((y[val] - (ym + Z_val_f @ th)) ** 2))

    mean_mse = fold_mse.mean(axis=0)
    se_mse = fold_mse.std(axis=0, ddof=1) / np.sqrt(n_folds)
    best_i = int(np.argmin(mean_mse))
    thresh_se = mean_mse[best_i] + 0.5 * se_mse[best_i]
    se_i = min(i for i, mv in enumerate(mean_mse) if mv <= thresh_se)

    L_full = estimate_lipschitz(Z)
    th_min, ym_min, pg_min = spam_fit(Z, y, p, K, lams[best_i], L_lip=L_full, max_iter=4000, tol=1e-6, check_kkt=True)
    th_se, ym_se, pg_se = spam_fit(Z, y, p, K, lams[se_i], L_lip=L_full, max_iter=4000, tol=1e-6, check_kkt=True)
    return (th_min, ym_min), (th_se, ym_se), max(pg_min, pg_se)


# 4. Hierarchical search path & closed-form Gaussian KL projection
def hierarchical_path_order(Z, target, p, K, max_terms=20, w_nl=1.2, return_pg_res=False):
    n = Z.shape[0]
    tc = target - target.mean()
    g_lin = np.abs(Z[:, :p].T @ tc) / n
    g_nl = np.array([np.linalg.norm(Z[:, p + j * K : p + (j + 1) * K].T @ tc) / n for j in range(p)])
    lam_max = float(np.max(np.maximum(g_lin, g_nl / (1.0 + w_nl))))
    lams = np.geomspace(lam_max * 0.98, lam_max * 0.015, 40)
    L_lip = estimate_lipschitz(Z)

    order, entered_lin, entered_nl = [], set(), set()
    theta_warm = None
    max_pg = 0.0
    for lam in lams:
        if return_pg_res:
            theta, _, pg_r = hier_group_lasso_fit(Z, target, p, K, lam, L_lip, max_iter=200, tol=1e-4, w_nl=w_nl, theta_init=theta_warm, check_kkt=True)
            max_pg = max(max_pg, pg_r)
        else:
            theta, _ = hier_group_lasso_fit(Z, target, p, K, lam, L_lip, max_iter=200, tol=1e-4, w_nl=w_nl, theta_init=theta_warm)
        theta_warm = theta
        beta = theta[:p]
        g_norms = np.linalg.norm(theta[p:].reshape(p, K), axis=1)

        new_lin = [(abs(beta[j]) + g_norms[j], j) for j in range(p)
                   if j not in entered_lin and (abs(beta[j]) > 1e-4 or g_norms[j] > 1e-4)]
        new_lin.sort(reverse=True)
        for _, j in new_lin:
            entered_lin.add(j)
            order.append(("lin", j))
            if len(order) >= max_terms:
                return (order, max_pg) if return_pg_res else order

        new_nl = [(g_norms[j], j) for j in range(p)
                  if j in entered_lin and j not in entered_nl and g_norms[j] > 1e-4]
        new_nl.sort(reverse=True)
        for _, j in new_nl:
            entered_nl.add(j)
            order.append(("nl", j))
            if len(order) >= max_terms:
                return (order, max_pg) if return_pg_res else order
    return (order, max_pg) if return_pg_res else order


def cols_for_terms(terms, p, K):
    cols = []
    for typ, j in terms:
        if typ == "lin":
            cols.append(j)
        else:
            cols.extend(range(p + j * K, p + (j + 1) * K))
    return cols


def project_submodel(Z_tr, Z_te, mu_ref, sig2_ref, terms, p, K):
    n = Z_tr.shape[0]
    cols = cols_for_terms(terms, p, K)
    if len(cols) == 0:
        a = float(mu_ref.mean())
        mu_sub_tr = np.full(n, a)
        mu_sub_te = np.full(Z_te.shape[0], a)
        coef = np.array([a])
    else:
        X_sub = np.column_stack([np.ones(n), Z_tr[:, cols]])
        XtX = X_sub.T @ X_sub + 1e-6 * np.eye(X_sub.shape[1])
        XtX[0, 0] -= 1e-6
        coef = np.linalg.solve(XtX, X_sub.T @ mu_ref)
        mu_sub_tr = X_sub @ coef
        mu_sub_te = np.column_stack([np.ones(Z_te.shape[0]), Z_te[:, cols]]) @ coef
    mse_proj = float(np.mean((mu_ref - mu_sub_tr) ** 2))
    kl = 0.5 * np.log(1.0 + mse_proj / max(sig2_ref, 1e-6))
    return mu_sub_te, float(kl), coef


def fit_ridge_ref(Z_tr, y_tr):
    """Tuned Ridge reference model for the 3-way reference-model ablation."""
    alphas = np.geomspace(1e-1, 1e4, 30)
    rc = RidgeCV(alphas=alphas).fit(Z_tr, y_tr)
    mu_ref = rc.predict(Z_tr)
    resid = y_tr - mu_ref
    # Effective degrees of freedom estimate for residual variance
    v_ref = float(max(np.mean(resid ** 2), 1e-4))
    return mu_ref, rc.coef_, float(rc.intercept_), v_ref


def cv_select_delta(X_tr, y_tr, p, K, max_terms=14, w_nl=1.2,
                    delta_grid=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40),
                    n_folds=5, seed=0, ref_type="horseshoe", screen_fn=None, p_screen=None):
    """Training-only 5-fold CV (0.5-SE) for delta (or size m for direct refit).
    If screen_fn is provided, screening is performed strictly inside each inner training fold.
    """
    n = X_tr.shape[0]
    rng = np.random.default_rng(seed + 999)
    folds = np.array_split(rng.permutation(n), n_folds)

    if ref_type == "direct":
        fold_mse = np.zeros((n_folds, max_terms + 1))
    else:
        fold_mse = np.zeros((n_folds, len(delta_grid)))

    for f in range(n_folds):
        val = folds[f]
        tr = np.concatenate([folds[k] for k in range(n_folds) if k != f])
        X_f_tr, X_f_val = X_tr[tr], X_tr[val]
        if screen_fn is not None and p_screen is not None:
            X_f_tr, X_f_val = screen_fn(X_f_tr, y_tr[tr], X_f_val, p_screen)
        p_f = X_f_tr.shape[1]
        Z_f_tr, Z_f_val, _ = make_basis(X_f_tr, X_f_val, K=K)

        if ref_type == "horseshoe":
            mu_f, _, _, v_f = fit_horseshoe_aplm(Z_f_tr, y_tr[tr], p_f, K, n_iter=1000, burn=400, seed=seed + f + 1)
            ord_f = hierarchical_path_order(Z_f_tr, mu_f, p_f, K, max_terms=max_terms, w_nl=w_nl)
            _, kl0_f, _ = project_submodel(Z_f_tr, Z_f_val, mu_f, v_f, [], p_f, K)
            preds_f, rkls_f = [], []
            for m in range(len(ord_f) + 1):
                p_val, kl_m, _ = project_submodel(Z_f_tr, Z_f_val, mu_f, v_f, ord_f[:m], p_f, K)
                preds_f.append(p_val)
                rkls_f.append(kl_m / max(kl0_f, 1e-8))
            for di, d in enumerate(delta_grid):
                msel = next((m for m, rkl in enumerate(rkls_f) if rkl <= d), len(ord_f))
                fold_mse[f, di] = float(np.mean((y_tr[val] - preds_f[msel]) ** 2))
        elif ref_type == "ridge":
            mu_f, _, _, v_f = fit_ridge_ref(Z_f_tr, y_tr[tr])
            ord_f = hierarchical_path_order(Z_f_tr, mu_f, p_f, K, max_terms=max_terms, w_nl=w_nl)
            _, kl0_f, _ = project_submodel(Z_f_tr, Z_f_val, mu_f, v_f, [], p_f, K)
            preds_f, rkls_f = [], []
            for m in range(len(ord_f) + 1):
                p_val, kl_m, _ = project_submodel(Z_f_tr, Z_f_val, mu_f, v_f, ord_f[:m], p_f, K)
                preds_f.append(p_val)
                rkls_f.append(kl_m / max(kl0_f, 1e-8))
            for di, d in enumerate(delta_grid):
                msel = next((m for m, rkl in enumerate(rkls_f) if rkl <= d), len(ord_f))
                fold_mse[f, di] = float(np.mean((y_tr[val] - preds_f[msel]) ** 2))
        elif ref_type == "direct":
            ord_f = hierarchical_path_order(Z_f_tr, y_tr[tr], p_f, K, max_terms=max_terms, w_nl=w_nl)
            last_mse = float(np.var(y_tr[val]))
            for m in range(max_terms + 1):
                if m <= len(ord_f):
                    p_val, _, _ = project_submodel(Z_f_tr, Z_f_val, y_tr[tr], 1.0, ord_f[:m], p_f, K)
                    last_mse = float(np.mean((y_tr[val] - p_val) ** 2))
                fold_mse[f, m] = last_mse

    mean_mse = fold_mse.mean(axis=0)
    se_mse = fold_mse.std(axis=0, ddof=1) / np.sqrt(n_folds)
    best_i = int(np.argmin(mean_mse))
    thresh = mean_mse[best_i] + 0.5 * se_mse[best_i]
    eligible = [i for i, mval in enumerate(mean_mse) if mval <= thresh]
    if ref_type == "direct":
        return int(min(eligible))  # smallest m within 0.5-SE
    return float(delta_grid[max(eligible)])  # largest delta (sparsest) within 0.5-SE


# 5. Simulation DGP & Evaluation (block-level + covariate-level 3-class accuracy)
def generate_sim_data(n_tr, n_te, p, rho, sigma, seed):
    rng = np.random.default_rng(seed)
    n_tot = n_tr + n_te
    if rho == 0.0:
        X = rng.standard_normal((n_tot, p))
    else:
        X = np.zeros((n_tot, p))
        X[:, 0] = rng.standard_normal(n_tot)
        scale = np.sqrt(1.0 - rho ** 2)
        for j in range(1, p):
            X[:, j] = rho * X[:, j - 1] + scale * rng.standard_normal(n_tot)
    X = np.clip(X, -2.5, 2.5)
    f_true = (
        1.6 * np.sin(1.5 * X[:, 0])
        + 1.1 * (X[:, 1] ** 2 - 1.0)
        + 1.2 * X[:, 2]
        - 1.0 * X[:, 3]
        + 0.35 * X[:, 4]
    )
    y = f_true + rng.normal(0.0, sigma, size=n_tot)
    return X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:]


def eval_recovery(selected_set, p):
    # Minimal hierarchically admissible active block set (7 blocks)
    true_blocks = {("lin", 0), ("lin", 1), ("lin", 2), ("lin", 3), ("lin", 4), ("nl", 0), ("nl", 1)}
    nl_tpr = 0.5 * (int(("nl", 0) in selected_set) + int(("nl", 1) in selected_set))
    lin_strong_tpr = 0.5 * (int(("lin", 2) in selected_set) + int(("lin", 3) in selected_set))
    lin_weak_tpr = float(("lin", 4) in selected_set)
    fp = len(selected_set - true_blocks)
    fdr = fp / len(selected_set) if len(selected_set) > 0 else 0.0

    # Covariate-level 3-class classification: 0=zero, 1=linear, 2=nonlinear
    true_cls = np.zeros(p, dtype=int)
    true_cls[0] = 2
    true_cls[1] = 2
    true_cls[2] = 1
    true_cls[3] = 1
    true_cls[4] = 1

    pred_cls = np.zeros(p, dtype=int)
    for typ, j in selected_set:
        if typ == "nl":
            pred_cls[j] = 2
        elif typ == "lin" and pred_cls[j] < 1:
            pred_cls[j] = 1

    cov_acc = float(np.mean(pred_cls == true_cls))
    active_acc = float(np.mean(pred_cls[:5] == true_cls[:5]))
    zero_spec = float(np.mean(pred_cls[5:] == 0))
    return {
        "nl": nl_tpr, "ls": lin_strong_tpr, "lw": lin_weak_tpr, "fdr": fdr,
        "cov_acc": cov_acc, "active_acc": active_acc, "zero_spec": zero_spec
    }


def ms(arr):
    arr = np.asarray(arr, dtype=float)
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(np.mean(arr)), "sd": sd}


def _extract_gl_set(th, p, K, thresh=1e-3):
    b = th[:p]
    gn = np.linalg.norm(th[p:].reshape(p, K), axis=1)
    sel = set()
    for j in range(p):
        if abs(b[j]) > thresh or gn[j] > thresh:
            sel.add(("lin", j))
        if gn[j] > thresh:
            sel.add(("nl", j))
    return sel


def _extract_spam_set(th, p, K, thresh=1e-3):
    b = th[:p]
    gn = np.linalg.norm(th[p:].reshape(p, K), axis=1)
    sel = set()
    for j in range(p):
        if np.sqrt(b[j] ** 2 + gn[j] ** 2) > thresh:
            # SpAM selects the full additive spline block (cannot separate linear from nonlinear)
            sel.add(("lin", j))
            sel.add(("nl", j))
    return sel


def _run_single_rep(rep, n_tr, n_te, p, K, rho, sigma, max_terms, deltas):
    seed = 3000 + rep
    X_tr, y_tr, X_te, y_te = generate_sim_data(n_tr, n_te, p, rho, sigma, seed)
    Z_tr, Z_te, _ = make_basis(X_tr, X_te, K=K)

    # 1. Proposed Horseshoe Reference Model (2 pooled chains)
    mu_ref, th_ref, ym_ref, v_ref, diag = fit_horseshoe_pooled(Z_tr, y_tr, p, K, n_iter=3000, burn=1200, seed=seed)
    pred_ref = ym_ref + Z_te @ th_ref
    ref_rmse = float(np.sqrt(np.mean((y_te - pred_ref) ** 2)))

    order = hierarchical_path_order(Z_tr, mu_ref, p, K, max_terms=max_terms, w_nl=1.2)
    _, kl0, _ = project_submodel(Z_tr, Z_te, mu_ref, v_ref, [], p, K)
    sub_preds, sub_rkls = [], []
    path_rmse = np.zeros(max_terms + 1)
    path_kl = np.zeros(max_terms + 1)
    for m in range(len(order) + 1):
        p_te, kl_m, _ = project_submodel(Z_tr, Z_te, mu_ref, v_ref, order[:m], p, K)
        rm = float(np.sqrt(np.mean((y_te - p_te) ** 2)))
        rkl = kl_m / max(kl0, 1e-8)
        sub_preds.append(rm)
        sub_rkls.append(rkl)
        if m <= max_terms:
            path_rmse[m] = rm
            path_kl[m] = rkl
    for m in range(len(order) + 1, max_terms + 1):
        path_rmse[m] = sub_preds[-1]
        path_kl[m] = sub_rkls[-1]

    proj_d_out = {}
    for d in deltas:
        m_sel = next((m for m, rkl in enumerate(sub_rkls) if rkl <= d), len(order))
        rec = eval_recovery(set(order[:m_sel]), p)
        rec["rmse"] = sub_preds[m_sel]
        rec["size"] = float(m_sel)
        proj_d_out[str(d)] = rec

    d_cv = cv_select_delta(X_tr, y_tr, p, K, max_terms=max_terms, w_nl=1.2, seed=seed, ref_type="horseshoe")
    m_cv = next((m for m, rkl in enumerate(sub_rkls) if rkl <= d_cv), len(order))
    proj_cv_out = eval_recovery(set(order[:m_cv]), p)
    proj_cv_out["rmse"] = sub_preds[m_cv]
    proj_cv_out["size"] = float(m_cv)
    proj_cv_out["delta"] = d_cv

    # 2. Ablation A: Ridge Reference + Exact Same Hierarchical Search & Projection
    mu_rid, _, _, v_rid = fit_ridge_ref(Z_tr, y_tr)
    ord_rid = hierarchical_path_order(Z_tr, mu_rid, p, K, max_terms=max_terms, w_nl=1.2)
    _, kl0_r, _ = project_submodel(Z_tr, Z_te, mu_rid, v_rid, [], p, K)
    rid_preds, rid_rkls = [], []
    for m in range(len(ord_rid) + 1):
        p_te, kl_m, _ = project_submodel(Z_tr, Z_te, mu_rid, v_rid, ord_rid[:m], p, K)
        rid_preds.append(float(np.sqrt(np.mean((y_te - p_te) ** 2))))
        rid_rkls.append(kl_m / max(kl0_r, 1e-8))
    d_rid = cv_select_delta(X_tr, y_tr, p, K, max_terms=max_terms, w_nl=1.2, seed=seed, ref_type="ridge")
    m_rid = next((m for m, rkl in enumerate(rid_rkls) if rkl <= d_rid), len(ord_rid))
    abl_ridge_out = eval_recovery(set(ord_rid[:m_rid]), p)
    abl_ridge_out["rmse"] = rid_preds[m_rid]
    abl_ridge_out["size"] = float(m_rid)
    abl_ridge_out["delta"] = d_rid

    # 3. Ablation B: Direct Hierarchical Search on raw y + OLS Refit
    ord_dir = hierarchical_path_order(Z_tr, y_tr, p, K, max_terms=max_terms, w_nl=1.2)
    m_dir = min(cv_select_delta(X_tr, y_tr, p, K, max_terms=max_terms, w_nl=1.2, seed=seed, ref_type="direct"), len(ord_dir))
    p_dir, _, _ = project_submodel(Z_tr, Z_te, y_tr, 1.0, ord_dir[:m_dir], p, K)
    abl_direct_out = eval_recovery(set(ord_dir[:m_dir]), p)
    abl_direct_out["rmse"] = float(np.sqrt(np.mean((y_te - p_dir) ** 2)))
    abl_direct_out["size"] = float(m_dir)

    # 4. Competitor 1: Hierarchical Group Lasso (min-CV & 0.5-SE, converged + KKT)
    (th_gl_min, ym_gl_min), (th_gl_se, ym_gl_se), kkt_gl = cv_hier_group_lasso(Z_tr, y_tr, p, K, n_folds=5, w_nl=1.2, seed=seed)
    sel_gl_min = _extract_gl_set(th_gl_min, p, K)
    gl_min_out = eval_recovery(sel_gl_min, p)
    gl_min_out["rmse"] = float(np.sqrt(np.mean((y_te - (ym_gl_min + Z_te @ th_gl_min)) ** 2)))
    gl_min_out["size"] = float(len(sel_gl_min))

    sel_gl_se = _extract_gl_set(th_gl_se, p, K)
    gl_se_out = eval_recovery(sel_gl_se, p)
    gl_se_out["rmse"] = float(np.sqrt(np.mean((y_te - (ym_gl_se + Z_te @ th_gl_se)) ** 2)))
    gl_se_out["size"] = float(len(sel_gl_se))

    # 5. Competitor 2: Published SpAM (Ravikumar et al., 2009; min-CV & 0.5-SE, converged + KKT)
    (th_sp_min, ym_sp_min), (th_sp_se, ym_sp_se), kkt_sp = cv_spam(Z_tr, y_tr, p, K, n_folds=5, seed=seed)
    sel_sp_min = _extract_spam_set(th_sp_min, p, K)
    sp_min_out = eval_recovery(sel_sp_min, p)
    sp_min_out["rmse"] = float(np.sqrt(np.mean((y_te - (ym_sp_min + Z_te @ th_sp_min)) ** 2)))
    sp_min_out["size"] = float(len(sel_sp_min))

    sel_sp_se = _extract_spam_set(th_sp_se, p, K)
    sp_se_out = eval_recovery(sel_sp_se, p)
    sp_se_out["rmse"] = float(np.sqrt(np.mean((y_te - (ym_sp_se + Z_te @ th_sp_se)) ** 2)))
    sp_se_out["size"] = float(len(sel_sp_se))

    # 6. Competitor 3: Linear Lasso (sklearn LassoCV; min-CV & 0.5-SE)
    (b_las_min, ym_las_min), (b_las_se, ym_las_se) = cv_linear_lasso(Z_tr[:, :p], y_tr, n_folds=5, seed=seed)
    sel_las_min = {("lin", j) for j in range(p) if abs(b_las_min[j]) > 1e-3}
    las_min_out = eval_recovery(sel_las_min, p)
    las_min_out["rmse"] = float(np.sqrt(np.mean((y_te - (ym_las_min + Z_te[:, :p] @ b_las_min)) ** 2)))
    las_min_out["size"] = float(len(sel_las_min))

    sel_las_se = {("lin", j) for j in range(p) if abs(b_las_se[j]) > 1e-3}
    las_se_out = eval_recovery(sel_las_se, p)
    las_se_out["rmse"] = float(np.sqrt(np.mean((y_te - (ym_las_se + Z_te[:, :p] @ b_las_se)) ** 2)))
    las_se_out["size"] = float(len(sel_las_se))

    return {
        "diag": diag,
        "kkt_gl": kkt_gl,
        "kkt_spam": kkt_sp,
        "ref_rmse": ref_rmse,
        "proj": proj_d_out,
        "proj_cv": proj_cv_out,
        "abl_ridge": abl_ridge_out,
        "abl_direct": abl_direct_out,
        "gl_min": gl_min_out,
        "gl_se": gl_se_out,
        "spam_min": sp_min_out,
        "spam_se": sp_se_out,
        "lasso_min": las_min_out,
        "lasso_se": las_se_out,
        "path_rmse": path_rmse,
        "path_kl": path_kl,
    }


def _agg_dicts(list_of_dicts):
    keys = list_of_dicts[0].keys()
    return {k: ms([d[k] for d in list_of_dicts]) for k in keys}


def run_scenario(name, n_tr, n_te, p, K, rho, sigma, n_reps=100, max_terms=14,
                 deltas=(0.10, 0.20, 0.30, 0.40), n_jobs=-1):
    reps = Parallel(n_jobs=n_jobs)(
        delayed(_run_single_rep)(rep, n_tr, n_te, p, K, rho, sigma, max_terms, deltas)
        for rep in range(n_reps)
    )

    rhat_s = [r["diag"]["rhat_sig2"] for r in reps]
    ess_s = [r["diag"]["ess_sig2"] for r in reps]
    rhat_m = [r["diag"]["rhat_mu"] for r in reps]
    ess_m = [r["diag"]["ess_mu"] for r in reps]

    diag_summary = {
        "rhat_sig2_mean": float(np.mean(rhat_s)),
        "rhat_sig2_median": float(np.median(rhat_s)),
        "rhat_sig2_p95": float(np.percentile(rhat_s, 95)),
        "rhat_sig2_max": float(np.max(rhat_s)),
        "ess_sig2_mean": float(np.mean(ess_s)),
        "ess_sig2_min": float(np.min(ess_s)),
        "rhat_mu_mean": float(np.mean(rhat_m)),
        "rhat_mu_median": float(np.median(rhat_m)),
        "rhat_mu_p95": float(np.percentile(rhat_m, 95)),
        "rhat_mu_max": float(np.max(rhat_m)),
        "ess_mu_mean": float(np.mean(ess_m)),
        "ess_mu_min": float(np.min(ess_m)),
        "max_kkt_gl": float(np.max([r["kkt_gl"] for r in reps])),
        "max_kkt_spam": float(np.max([r["kkt_spam"] for r in reps])),
    }

    return {
        "name": name,
        "settings": {"n_tr": n_tr, "n_te": n_te, "p": p, "K": K, "D": p * (K + 1), "rho": rho, "sigma": sigma, "n_reps": n_reps, "max_terms": max_terms},
        "diagnostics": diag_summary,
        "ref": {"rmse": ms([r["ref_rmse"] for r in reps]), "size": float(2 * p)},
        "proj": {str(d): _agg_dicts([r["proj"][str(d)] for r in reps]) for d in deltas},
        "proj_cv": _agg_dicts([r["proj_cv"] for r in reps]),
        "abl_ridge": _agg_dicts([r["abl_ridge"] for r in reps]),
        "abl_direct": _agg_dicts([r["abl_direct"] for r in reps]),
        "gl_min": _agg_dicts([r["gl_min"] for r in reps]),
        "gl_se": _agg_dicts([r["gl_se"] for r in reps]),
        "spam_min": _agg_dicts([r["spam_min"] for r in reps]),
        "spam_se": _agg_dicts([r["spam_se"] for r in reps]),
        "lasso_min": _agg_dicts([r["lasso_min"] for r in reps]),
        "lasso_se": _agg_dicts([r["lasso_se"] for r in reps]),
        "path_rmse_mean": np.mean([r["path_rmse"] for r in reps], axis=0).tolist(),
        "path_kl_mean": np.mean([r["path_kl"] for r in reps], axis=0).tolist(),
    }


def _run_sens_rep(rep):
    M_grid = [14, 20, 30]
    w_grid = [0.8, 1.2, 1.6]
    seed = 3000 + rep
    X_tr, y_tr, X_te, y_te = generate_sim_data(120, 100, 150, 0.0, 1.0, seed)
    Z_tr, Z_te, _ = make_basis(X_tr, X_te, K=4)
    mu_ref, _, _, v_ref, _ = fit_horseshoe_pooled(Z_tr, y_tr, 150, 4, n_iter=1600, burn=600, seed=seed)
    _, kl0, _ = project_submodel(Z_tr, Z_te, mu_ref, v_ref, [], 150, 4)

    order_30 = hierarchical_path_order(Z_tr, mu_ref, 150, 4, max_terms=30, w_nl=1.2)
    preds_30, rkls_30 = [], []
    for m in range(len(order_30) + 1):
        p_te, kl_m, _ = project_submodel(Z_tr, Z_te, mu_ref, v_ref, order_30[:m], 150, 4)
        preds_30.append(float(np.sqrt(np.mean((y_te - p_te) ** 2))))
        rkls_30.append(kl_m / max(kl0, 1e-8))
    out_M = {}
    for M in M_grid:
        cap = min(M, len(order_30))
        m_sel = next((m for m in range(cap + 1) if rkls_30[m] <= 0.30), cap)
        rec = eval_recovery(set(order_30[:m_sel]), 150)
        rec["rmse"] = preds_30[m_sel]
        rec["size"] = float(m_sel)
        out_M[str(M)] = rec

    out_w = {}
    for w in w_grid:
        ord_w = hierarchical_path_order(Z_tr, mu_ref, 150, 4, max_terms=14, w_nl=w)
        preds_w, rkls_w = [], []
        for m in range(len(ord_w) + 1):
            p_te, kl_m, _ = project_submodel(Z_tr, Z_te, mu_ref, v_ref, ord_w[:m], 150, 4)
            preds_w.append(float(np.sqrt(np.mean((y_te - p_te) ** 2))))
            rkls_w.append(kl_m / max(kl0, 1e-8))
        m_sel = next((m for m, rkl in enumerate(rkls_w) if rkl <= 0.30), len(ord_w))
        rec = eval_recovery(set(ord_w[:m_sel]), 150)
        rec["rmse"] = preds_w[m_sel]
        rec["size"] = float(m_sel)
        out_w[str(w)] = rec
    return out_M, out_w


def run_sensitivity_Mw(n_reps=30, n_jobs=-1):
    reps = Parallel(n_jobs=n_jobs)(delayed(_run_sens_rep)(rep) for rep in range(n_reps))
    M_keys = ["14", "20", "30"]
    w_keys = ["0.8", "1.2", "1.6"]
    return {
        "n_reps": n_reps,
        "M_sensitivity": {M: _agg_dicts([r[0][M] for r in reps]) for M in M_keys},
        "w_sensitivity": {w: _agg_dicts([r[1][w] for r in reps]) for w in w_keys},
    }


def make_sim_figures(results):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: Projection path in S1 and S2
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax, key, title in [(axes[0], "S1", "S1 (p=150, rho=0)"), (axes[1], "S2", "S2 (p=150, rho=0.5)")]:
        if key not in results:
            continue
        r = results[key]
        ms_grid = np.arange(len(r["path_rmse_mean"]))
        ax.plot(ms_grid, r["path_rmse_mean"], "o-", color="#1f4e79", lw=1.6, ms=4, label="Projected Test RMSE")
        ax.axhline(r["ref"]["rmse"]["mean"], color="#555555", ls="--", lw=1.2, label="Full Reference RMSE")
        ax.set_xlabel("Submodel size m (blocks)")
        ax.set_ylabel("Mean Test RMSE")
        ax.set_title(title)
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(ms_grid, r["path_kl_mean"], "s:", color="#b03a2e", lw=1.3, ms=3.5, label="Relative KL loss")
        ax2.axhline(0.30, color="#b03a2e", ls="-.", lw=0.9, alpha=0.6)
        ax2.set_ylabel("KL(m) / KL(0)", color="#b03a2e")
        ax2.tick_params(axis="y", colors="#b03a2e")
        if key == "S1":
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig("fig_sim_path_journal.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Structure recovery in S1 + delta sensitivity
    if "S1" in results:
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
        s1 = results["S1"]
        metrics = ["NL TPR", "Strong Lin TPR", "Weak Lin TPR", "Block FDR"]
        x = np.arange(len(metrics))
        w_bar = 0.22
        v_cv = [100 * s1["proj_cv"]["nl"]["mean"], 100 * s1["proj_cv"]["ls"]["mean"], 100 * s1["proj_cv"]["lw"]["mean"], 100 * s1["proj_cv"]["fdr"]["mean"]]
        v_gl = [100 * s1["gl_se"]["nl"]["mean"], 100 * s1["gl_se"]["ls"]["mean"], 100 * s1["gl_se"]["lw"]["mean"], 100 * s1["gl_se"]["fdr"]["mean"]]
        v_sp = [100 * s1["spam_se"]["nl"]["mean"], 100 * s1["spam_se"]["ls"]["mean"], 100 * s1["spam_se"]["lw"]["mean"], 100 * s1["spam_se"]["fdr"]["mean"]]
        axes[0].bar(x - w_bar, v_cv, w_bar, label="ProjPred-CV", color="#1f4e79")
        axes[0].bar(x, v_gl, w_bar, label="Hier GL (0.5-SE)", color="#5b9bd5")
        axes[0].bar(x + w_bar, v_sp, w_bar, label="SpAM (0.5-SE)", color="#a6a6a6")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(metrics, fontsize=8)
        axes[0].set_ylabel("Percentage (%)")
        axes[0].set_ylim(0, 112)
        axes[0].set_title("Structure Recovery in S1")
        axes[0].legend(fontsize=7.5, frameon=False)

        d_vals = [0.10, 0.20, 0.30, 0.40]
        axes[1].plot(d_vals, [100 * s1["proj"][str(d)]["nl"]["mean"] for d in d_vals], "o-", color="#1f4e79", label="NL TPR")
        axes[1].plot(d_vals, [100 * s1["proj"][str(d)]["lw"]["mean"] for d in d_vals], "s--", color="#2e7d32", label="Weak Lin TPR")
        axes[1].plot(d_vals, [100 * s1["proj"][str(d)]["fdr"]["mean"] for d in d_vals], "^:", color="#b03a2e", label="Block FDR")
        axes[1].set_xlabel("Relative KL threshold delta")
        axes[1].set_ylabel("Percentage (%)")
        axes[1].set_ylim(0, 108)
        axes[1].set_title("Threshold Sensitivity in S1")
        axes[1].legend(fontsize=7.5, frameon=False)
        fig.tight_layout()
        fig.savefig("fig_sim_recovery_journal.pdf", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ProjPred-APLM Simulation Benchmark")
    parser.add_argument("--n-reps", type=int, default=100, help="Monte Carlo replications per scenario")
    parser.add_argument("--sens-reps", type=int, default=30, help="Replications for M/w sensitivity")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel workers (-1 = all CPUs)")
    parser.add_argument("--scenarios", nargs="+", default=["S1", "S2", "S3", "S4", "S5"], help="Scenarios to run")
    parser.add_argument("--skip-sens", action="store_true", help="Skip M/w sensitivity check")
    parser.add_argument("--out", type=str, default="sim_results_journal_v4.json", help="Output JSON path")
    args = parser.parse_args()

    t0 = time.time()
    all_scenarios = {
        "S1": (120, 100, 150, 4, 0.0, 1.0, 14),
        "S2": (120, 100, 150, 4, 0.5, 1.0, 14),
        "S3": (120, 100, 30,  4, 0.0, 1.0, 14),
        "S4": (120, 100, 150, 4, 0.7, 1.0, 14),
        "S5": (120, 100, 250, 4, 0.0, 1.0, 14),
    }

    results = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            results = json.load(f)

    for key in args.scenarios:
        n_tr, n_te, p, K, rho, sigma, M = all_scenarios[key]
        ts = time.time()
        print(f"Running {key} (p={p}, rho={rho}, n_reps={args.n_reps}, n_jobs={args.n_jobs})...", flush=True)
        results[key] = run_scenario(key, n_tr, n_te, p, K, rho, sigma, n_reps=args.n_reps, max_terms=M, n_jobs=args.n_jobs)
        d = results[key]["diagnostics"]
        print(
            f"  {key} done in {time.time()-ts:.1f}s | CV-RMSE={results[key]['proj_cv']['rmse']['mean']:.3f}, "
            f"Ref-RMSE={results[key]['ref']['rmse']['mean']:.3f}, SpAM-SE={results[key]['spam_se']['rmse']['mean']:.3f}, "
            f"Rhat(sig2) med={d['rhat_sig2_median']:.3f}/p95={d['rhat_sig2_p95']:.3f}, KKT={d['max_kkt_gl']:.1e}/{d['max_kkt_spam']:.1e}",
            flush=True,
        )
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    if not args.skip_sens:
        ts = time.time()
        print(f"Running sensitivity checks on M and w (S1, n_reps={args.sens_reps})...", flush=True)
        results["sensitivity"] = run_sensitivity_Mw(n_reps=args.sens_reps, n_jobs=args.n_jobs)
        print(f"  Sensitivity done in {time.time()-ts:.1f}s", flush=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    make_sim_figures(results)
    print(f"All requested simulations completed in {time.time()-t0:.1f}s!", flush=True)
