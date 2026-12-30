import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.io import arff
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from projpred_aplm_sim import (
    make_basis, fit_horseshoe_pooled, fit_ridge_ref,
    hierarchical_path_order, project_submodel, cv_select_delta,
    cv_hier_group_lasso, cv_linear_lasso, cv_spam, ms, _agg_dicts
)


def load_riboflavin(path):
    raw, _ = arff.loadarff(path)
    df = pd.DataFrame(raw)
    y = df.iloc[:, 0].to_numpy(dtype=float)
    X = df.iloc[:, 1:].to_numpy(dtype=float)
    names = list(df.columns[1:])
    return X, y, names


def load_tecator(path):
    raw, _ = arff.loadarff(path)
    df = pd.DataFrame(raw)
    abs_cols = [c for c in df.columns if c.startswith("absorbance_")]
    X = df[abs_cols].to_numpy(dtype=float)
    y = df["fat"].to_numpy(dtype=float)
    return X, y, abs_cols


def screen_top_p(X_tr, y_tr, X_te, names, p_keep):
    if X_tr.shape[1] <= p_keep:
        return X_tr, X_te, names
    yc = y_tr - y_tr.mean()
    Xc = X_tr - X_tr.mean(axis=0, keepdims=True)
    denom = np.sqrt(np.sum(Xc ** 2, axis=0) * np.sum(yc ** 2)) + 1e-12
    corrs = np.abs((Xc.T @ yc) / denom)
    idx = np.argsort(corrs)[::-1][:p_keep]
    return X_tr[:, idx], X_te[:, idx], [names[i] for i in idx]


def _screen_inner(X_tr, y_tr, X_val, p_keep):
    X_s_tr, X_s_val, _ = screen_top_p(X_tr, y_tr, X_val, list(range(X_tr.shape[1])), p_keep)
    return X_s_tr, X_s_val


def _count_gl(th, p, K, thresh=1e-4):
    gn = np.linalg.norm(th[p:].reshape(p, K), axis=1)
    n_lin = int(np.sum((np.abs(th[:p]) > thresh) | (gn > thresh)))
    n_nl = int(np.sum(gn > thresh))
    return float(n_lin + n_nl), float(n_lin), float(n_nl)


def _count_spam(th, p, K, thresh=1e-4):
    gn = np.linalg.norm(th[p:].reshape(p, K), axis=1)
    n_act = int(np.sum(np.sqrt(th[:p] ** 2 + gn ** 2) > thresh))
    # Each active covariate in SpAM activates a full additive spline block (lin + nl)
    return float(2 * n_act), float(n_act), float(n_act)


def _run_real_split(sp, X, y, feat_names, n_tr, p_screen, K, max_terms, w_nl, deltas, base_seed):
    seed = base_seed + sp * 37
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

    X_tr_raw, X_te_raw = X[tr_idx], X[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    # Outer screening uses training split only
    X_tr, X_te, _ = screen_top_p(X_tr_raw, y_tr, X_te_raw, feat_names, p_screen)
    p = X_tr.shape[1]
    Z_tr, Z_te = make_basis(X_tr, X_te, K=K)[:2]

    # 1. Proposed Horseshoe Reference Model (2 pooled chains on every split)
    mu_ref, th_ref, ym_ref, v_ref, diag = fit_horseshoe_pooled(Z_tr, y_tr, p, K, n_iter=2000, burn=800, seed=seed)
    pred_ref = ym_ref + Z_te @ th_ref
    ref_rmse = float(np.sqrt(np.mean((y_te - pred_ref) ** 2)))

    order, pg_path = hierarchical_path_order(Z_tr, mu_ref, p, K, max_terms=max_terms, w_nl=w_nl, return_pg_res=True)
    path_r, path_k, preds = [], [], []
    for m in range(len(order) + 1):
        p_te, kl_m, _ = project_submodel(Z_tr, Z_te, mu_ref, v_ref, order[:m], p, K)
        path_r.append(float(np.sqrt(np.mean((y_te - p_te) ** 2))))
        path_k.append(kl_m)
        preds.append(p_te)

    kl0 = max(path_k[0], 1e-12)
    rel_kl = [k / kl0 for k in path_k]
    while len(path_r) < max_terms + 1:
        path_r.append(path_r[-1])
        rel_kl.append(rel_kl[-1])

    proj_d = {}
    for d in deltas:
        m_sel = next((m for m, rk in enumerate(rel_kl) if rk <= d), len(order))
        sel = order[:m_sel]
        proj_d[str(d)] = {
            "rmse": float(np.sqrt(np.mean((y_te - preds[min(m_sel, len(preds) - 1)]) ** 2))),
            "size": float(m_sel),
            "n_lin": float(sum(1 for t, _ in sel if t == "lin")),
            "n_nl": float(sum(1 for t, _ in sel if t == "nl")),
            "unattained": float(rel_kl[len(order)] > d),
        }

    # Leakage-free inner CV: pass full raw X_tr_raw so top-p_screen screening runs INSIDE each inner fold!
    use_inner_screen = X_tr_raw.shape[1] > p_screen
    s_fn = _screen_inner if use_inner_screen else None
    X_for_cv = X_tr_raw if use_inner_screen else X_tr

    d_cv = cv_select_delta(
        X_for_cv, y_tr, p, K, max_terms=max_terms, w_nl=w_nl, seed=seed + 100,
        ref_type="horseshoe", screen_fn=s_fn, p_screen=p_screen
    )
    m_cv = next((m for m, rk in enumerate(rel_kl) if rk <= d_cv), len(order))
    sel_cv = order[:m_cv]
    proj_cv = {
        "rmse": float(np.sqrt(np.mean((y_te - preds[min(m_cv, len(preds) - 1)]) ** 2))),
        "size": float(m_cv),
        "n_lin": float(sum(1 for t, _ in sel_cv if t == "lin")),
        "n_nl": float(sum(1 for t, _ in sel_cv if t == "nl")),
        "delta": d_cv,
        "unattained": float(rel_kl[len(order)] > d_cv),
    }

    # 2. Ablation A: Ridge Reference + Projection (leakage-free inner CV)
    mu_rid, _, _, v_rid = fit_ridge_ref(Z_tr, y_tr)
    ord_rid = hierarchical_path_order(Z_tr, mu_rid, p, K, max_terms=max_terms, w_nl=w_nl)
    _, kl0_r, _ = project_submodel(Z_tr, Z_te, mu_rid, v_rid, [], p, K)
    rid_preds, rid_rkls = [], []
    for m in range(len(ord_rid) + 1):
        p_te, kl_m, _ = project_submodel(Z_tr, Z_te, mu_rid, v_rid, ord_rid[:m], p, K)
        rid_preds.append(float(np.sqrt(np.mean((y_te - p_te) ** 2))))
        rid_rkls.append(kl_m / max(kl0_r, 1e-12))
    d_rid = cv_select_delta(
        X_for_cv, y_tr, p, K, max_terms=max_terms, w_nl=w_nl, seed=seed + 100,
        ref_type="ridge", screen_fn=s_fn, p_screen=p_screen
    )
    m_rid = next((m for m, rk in enumerate(rid_rkls) if rk <= d_rid), len(ord_rid))
    sel_rid = ord_rid[:m_rid]
    abl_ridge = {
        "rmse": rid_preds[min(m_rid, len(rid_preds) - 1)],
        "size": float(m_rid),
        "n_lin": float(sum(1 for t, _ in sel_rid if t == "lin")),
        "n_nl": float(sum(1 for t, _ in sel_rid if t == "nl")),
        "unattained": float(rid_rkls[-1] > d_rid),
    }

    # 3. Ablation B: Direct HGL on raw y + OLS Refit (leakage-free inner CV)
    ord_dir = hierarchical_path_order(Z_tr, y_tr, p, K, max_terms=max_terms, w_nl=w_nl)
    m_dir = min(
        cv_select_delta(
            X_for_cv, y_tr, p, K, max_terms=max_terms, w_nl=w_nl, seed=seed + 100,
            ref_type="direct", screen_fn=s_fn, p_screen=p_screen
        ),
        len(ord_dir),
    )
    p_dir, _, _ = project_submodel(Z_tr, Z_te, y_tr, 1.0, ord_dir[:m_dir], p, K)
    sel_dir = ord_dir[:m_dir]
    abl_direct = {
        "rmse": float(np.sqrt(np.mean((y_te - p_dir) ** 2))),
        "size": float(m_dir),
        "n_lin": float(sum(1 for t, _ in sel_dir if t == "lin")),
        "n_nl": float(sum(1 for t, _ in sel_dir if t == "nl")),
    }

    # 4. Hierarchical Group Lasso (min-CV & 0.5-SE, converged + KKT)
    (th_gl_min, ym_gl_min), (th_gl_se, ym_gl_se), pg_gl = cv_hier_group_lasso(Z_tr, y_tr, p, K, w_nl=w_nl, seed=seed + 200, X_raw=X_for_cv, select_fn=s_fn, p_keep=p_screen)
    sz_m, nl_m, nn_m = _count_gl(th_gl_min, p, K)
    gl_min = {"rmse": float(np.sqrt(np.mean((y_te - (ym_gl_min + Z_te @ th_gl_min)) ** 2))), "size": sz_m, "n_lin": nl_m, "n_nl": nn_m}
    sz_s, nl_s, nn_s = _count_gl(th_gl_se, p, K)
    gl_se = {"rmse": float(np.sqrt(np.mean((y_te - (ym_gl_se + Z_te @ th_gl_se)) ** 2))), "size": sz_s, "n_lin": nl_s, "n_nl": nn_s}

    # 5. Published SpAM (Ravikumar et al., 2009; min-CV & 0.5-SE, converged + KKT)
    (th_sp_min, ym_sp_min), (th_sp_se, ym_sp_se), pg_sp = cv_spam(Z_tr, y_tr, p, K, seed=seed + 250, X_raw=X_for_cv, select_fn=s_fn, p_keep=p_screen)
    sz_m, nl_m, nn_m = _count_spam(th_sp_min, p, K)
    spam_min = {"rmse": float(np.sqrt(np.mean((y_te - (ym_sp_min + Z_te @ th_sp_min)) ** 2))), "size": sz_m, "n_lin": nl_m, "n_nl": nn_m}
    sz_s, nl_s, nn_s = _count_spam(th_sp_se, p, K)
    spam_se = {"rmse": float(np.sqrt(np.mean((y_te - (ym_sp_se + Z_te @ th_sp_se)) ** 2))), "size": sz_s, "n_lin": nl_s, "n_nl": nn_s}

    # 6. Linear Lasso (sklearn LassoCV; min-CV & 0.5-SE)
    (b_las_min, ym_las_min), (b_las_se, ym_las_se) = cv_linear_lasso(Z_tr[:, :p], y_tr, seed=seed + 300, X_raw=X_for_cv, select_fn=s_fn, p_keep=p_screen)
    las_min = {"rmse": float(np.sqrt(np.mean((y_te - (ym_las_min + Z_te[:, :p] @ b_las_min)) ** 2))), "size": float(np.sum(np.abs(b_las_min) > 1e-4))}
    las_se = {"rmse": float(np.sqrt(np.mean((y_te - (ym_las_se + Z_te[:, :p] @ b_las_se)) ** 2))), "size": float(np.sum(np.abs(b_las_se) > 1e-4))}

    return {
        "diag": diag, "pg_gl": pg_gl, "pg_spam": pg_sp, "pg_path": pg_path,
        "ref_rmse": ref_rmse, "ref_size": float(2 * p),
        "proj": proj_d, "proj_cv": proj_cv,
        "abl_ridge": abl_ridge, "abl_direct": abl_direct,
        "gl_min": gl_min, "gl_se": gl_se,
        "spam_min": spam_min, "spam_se": spam_se,
        "lasso_min": las_min, "lasso_se": las_se,
        "path_rmse": path_r[: max_terms + 1],
        "path_kl": rel_kl[: max_terms + 1],
    }


def run_real_benchmark(name, X, y, feat_names, p_screen=100, K=4, n_splits=10,
                       train_frac=0.7, max_terms=14, w_nl=1.2,
                       deltas=(0.10, 0.20, 0.30), base_seed=5000, n_jobs=-1):
    n = len(y)
    n_tr = int(round(n * train_frac))

    splits = Parallel(n_jobs=n_jobs)(
        delayed(_run_real_split)(sp, X, y, feat_names, n_tr, p_screen, K, max_terms, w_nl, deltas, base_seed)
        for sp in range(n_splits)
    )

    rhat_s = [s["diag"]["rhat_sig2"] for s in splits]
    ess_s = [s["diag"]["ess_sig2"] for s in splits]
    rhat_m = [s["diag"]["rhat_mu"] for s in splits]
    ess_m = [s["diag"]["ess_mu"] for s in splits]
    diag = {
        "rhat_sig2_mean": float(np.mean(rhat_s)), "rhat_sig2_max": float(np.max(rhat_s)),
        "ess_sig2_mean": float(np.mean(ess_s)), "ess_sig2_min": float(np.min(ess_s)),
        "rhat_mu_mean": float(np.mean(rhat_m)), "rhat_mu_max": float(np.max(rhat_m)),
        "ess_mu_mean": float(np.mean(ess_m)), "ess_mu_min": float(np.min(ess_m)),
        "max_pg_gl": float(np.max([s["pg_gl"] for s in splits])),
        "max_pg_spam": float(np.max([s["pg_spam"] for s in splits])),
        "max_pg_path": float(np.max([s["pg_path"] for s in splits])),
    }

    # Full-sample structure inspection (with leakage-free inner CV)
    X_full, _, full_names = screen_top_p(X, y, X[:2], feat_names, p_screen)
    p_f = X_full.shape[1]
    Z_full = make_basis(X_full, X_full[:2], K=K)[0]
    mu_f, _, _, v_f, full_diag = fit_horseshoe_pooled(Z_full, y, p_f, K, n_iter=2000, burn=800, seed=base_seed + 999)
    order_f = hierarchical_path_order(Z_full, mu_f, p_f, K, max_terms=max_terms, w_nl=w_nl)
    kl_f = [project_submodel(Z_full, Z_full[:2], mu_f, v_f, order_f[:m], p_f, K)[1] for m in range(len(order_f) + 1)]
    rel_kl_f = [k / max(kl_f[0], 1e-12) for k in kl_f]
    use_inner = X.shape[1] > p_screen
    d_full = cv_select_delta(
        X if use_inner else X_full, y, p_f, K, max_terms=max_terms, w_nl=w_nl,
        seed=base_seed + 999, ref_type="horseshoe",
        screen_fn=_screen_inner if use_inner else None, p_screen=p_screen
    )
    m_full = next((m for m, rk in enumerate(rel_kl_f) if rk <= d_full), len(order_f))
    sel_full = [(t, full_names[j]) for t, j in order_f[:m_full]]

    return {
        "name": name,
        "settings": {"n": n, "n_tr": n_tr, "n_te": n - n_tr, "p_raw": X.shape[1],
                     "p_used": p_f, "K": K, "D": p_f * (K + 1), "n_splits": n_splits},
        "diagnostics": diag,
        "ref": {"rmse": ms([s["ref_rmse"] for s in splits]), "size": float(np.mean([s["ref_size"] for s in splits]))},
        "proj": {str(d): _agg_dicts([s["proj"][str(d)] for s in splits]) for d in deltas},
        "proj_cv": _agg_dicts([s["proj_cv"] for s in splits]),
        "abl_ridge": _agg_dicts([s["abl_ridge"] for s in splits]),
        "abl_direct": _agg_dicts([s["abl_direct"] for s in splits]),
        "gl_min": _agg_dicts([s["gl_min"] for s in splits]),
        "gl_se": _agg_dicts([s["gl_se"] for s in splits]),
        "spam_min": _agg_dicts([s["spam_min"] for s in splits]),
        "spam_se": _agg_dicts([s["spam_se"] for s in splits]),
        "lasso_min": _agg_dicts([s["lasso_min"] for s in splits]),
        "lasso_se": _agg_dicts([s["lasso_se"] for s in splits]),
        "path_rmse_mean": np.mean([s["path_rmse"] for s in splits], axis=0).tolist(),
        "path_kl_mean": np.mean([s["path_kl"] for s in splits], axis=0).tolist(),
        "full_fit": {
            "delta_cv": d_full, "m_sel": m_full, "selected_blocks": sel_full,
            "path_blocks": [(t, full_names[j]) for t, j in order_f],
            "rel_kl": rel_kl_f, "diagnostics": full_diag
        }
    }


def make_real_figure(res_ribo, res_tec):
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False})
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    panels = [
        (res_ribo, "Riboflavin (n=71, p_sel=100)", "Test RMSE (log riboflavin)"),
        (res_tec, "Tecator NIR (n=240, p=100)", "Test RMSE (% fat)")
    ]
    for ax, (r, title, ylab) in zip(axes, panels):
        ms_grid = np.arange(len(r["path_rmse_mean"]))
        l1 = ax.plot(ms_grid, r["path_rmse_mean"], "o-", color="#1f4e79", lw=1.6, ms=4, label="Projected Test RMSE")
        l2 = ax.axhline(r["ref"]["rmse"]["mean"], color="#555555", ls="--", lw=1.2, label="Full Reference RMSE")
        l3 = ax.axhline(r["spam_se"]["rmse"]["mean"], color="#2e7d32", ls="-.", lw=1.1, label="SpAM (0.5-SE) RMSE")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Submodel size m (blocks)")
        ax.set_ylabel(ylab)
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        l4 = ax2.plot(ms_grid, r["path_kl_mean"], "s:", color="#b03a2e", lw=1.3, ms=3.5, label="Relative KL loss")
        ax2.set_ylabel("KL(m) / KL(0)", color="#b03a2e")
        ax2.tick_params(axis="y", colors="#b03a2e")
        ax2.set_ylim(-0.02, 1.05)
        if ax is axes[0]:
            lines = l1 + [l2, l3] + l4
            labels = [ln.get_label() for ln in lines]
            ax.legend(lines, labels, frameon=False, loc="upper right", fontsize=8.0)
    plt.tight_layout()
    plt.savefig("fig_real_paths_journal.pdf", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ProjPred-APLM Real-Data Benchmark")
    parser.add_argument("--n-splits", type=int, default=10, help="Number of random train/test splits")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel workers (-1 = all CPUs)")
    parser.add_argument("--data-dir", type=str, default="../intermediate", help="Directory containing arff files")
    parser.add_argument("--out", type=str, default="real_results_journal_v5.json", help="Output JSON path")
    args = parser.parse_args()

    t0 = time.time()
    X_ribo, y_ribo, names_ribo = load_riboflavin(f"{args.data_dir}/riboflavin.arff")
    print(f"Running Riboflavin (n={len(y_ribo)}, p_raw={X_ribo.shape[1]}, p_scr=100, {args.n_splits} splits)...", flush=True)
    res_ribo = run_real_benchmark("Riboflavin", X_ribo, y_ribo, names_ribo, p_screen=100, n_splits=args.n_splits, base_seed=5100, n_jobs=args.n_jobs)
    dr = res_ribo["diagnostics"]
    print(
        f"  Riboflavin done in {time.time()-t0:.1f}s | CV-RMSE={res_ribo['proj_cv']['rmse']['mean']:.3f}, "
        f"Ref={res_ribo['ref']['rmse']['mean']:.3f}, SpAM-SE={res_ribo['spam_se']['rmse']['mean']:.3f}, "
        f"Rhat(sig2) mean={dr['rhat_sig2_mean']:.3f}/max={dr['rhat_sig2_max']:.3f}",
        flush=True,
    )

    t1 = time.time()
    X_tec, y_tec, names_tec = load_tecator(f"{args.data_dir}/tecator.arff")
    print(f"Running Tecator (n={len(y_tec)}, p={X_tec.shape[1]}, {args.n_splits} splits)...", flush=True)
    res_tec = run_real_benchmark("Tecator", X_tec, y_tec, names_tec, p_screen=100, n_splits=args.n_splits, base_seed=6100, n_jobs=args.n_jobs)
    dt = res_tec["diagnostics"]
    print(
        f"  Tecator done in {time.time()-t1:.1f}s | CV-RMSE={res_tec['proj_cv']['rmse']['mean']:.3f}, "
        f"Ref={res_tec['ref']['rmse']['mean']:.3f}, SpAM-SE={res_tec['spam_se']['rmse']['mean']:.3f}, "
        f"Rhat(sig2) mean={dt['rhat_sig2_mean']:.3f}/max={dt['rhat_sig2_max']:.3f}",
        flush=True,
    )

    all_real = {"riboflavin": res_ribo, "tecator": res_tec}
    with open(args.out, "w") as f:
        json.dump(all_real, f, indent=2)
    make_real_figure(res_ribo, res_tec)
    print(f"All real-data experiments finished in {time.time()-t0:.1f}s!", flush=True)
