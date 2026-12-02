import pandas as pd
import numpy as np

df = pd.read_csv('results/kaggle_runs/results_benchmark.csv')

models = [
    'pso_tcwavkan',
    'no_pso',
    'random_search',
    'dlinear',
    'nlinear',
    'patchtst',
    'itransformer',
    'moderntcn',
    'fedformer',
    'timekan',
    'thermal_ode',
]

model_labels = {
    'pso_tcwavkan': r'\textbf{PSO-TCWavKAN (Ours)}',
    'no_pso': 'TCWavKAN (w/o PSO)',
    'random_search': 'TCWavKAN (Rand. Init)',
    'dlinear': 'DLinear',
    'nlinear': 'NLinear',
    'patchtst': 'PatchTST',
    'itransformer': 'iTransformer',
    'moderntcn': 'ModernTCN',
    'fedformer': 'FEDformer',
    'timekan': 'TimeKAN',
    'thermal_ode': 'ThermalODE',
}

horizons = [96, 192, 336, 720]

def build_latex_table(dataset, label, caption):
    sub = df[df['dataset'] == dataset]
    # compute per (model, horizon)
    # also compute per-model average across available horizons
    metrics = {} # (m, h) -> (mse_mean, mse_std, mae_mean, mae_std)
    for m in models:
        m_df = sub[sub['model'] == m]
        m_mses, m_maes = [], []
        for h in horizons:
            h_df = m_df[m_df['horizon'] == h]
            if len(h_df) > 0:
                mse_m = float(h_df['mse'].mean())
                mse_s = float(h_df['mse'].std(ddof=1)) if len(h_df) > 1 else 0.0
                mae_m = float(h_df['mae'].mean())
                mae_s = float(h_df['mae'].std(ddof=1)) if len(h_df) > 1 else 0.0
                metrics[(m, h)] = (mse_m, mse_s, mae_m, mae_s)
                m_mses.append(mse_m)
                m_maes.append(mae_m)
            else:
                metrics[(m, h)] = None
        if len(m_mses) == 4:
            metrics[(m, 'avg')] = (float(np.mean(m_mses)), float(np.mean(m_maes)))
        elif len(m_mses) > 0:
            metrics[(m, 'avg')] = (float(np.mean(m_mses)), float(np.mean(m_maes)))
        else:
            metrics[(m, 'avg')] = None

    # Determine best and second-best for each column
    col_keys = horizons + ['avg']
    best_mse = {}
    second_mse = {}
    best_mae = {}
    second_mae = {}

    for k in col_keys:
        mse_vals = []
        mae_vals = []
        for m in models:
            val = metrics.get((m, k))
            if val is not None:
                if k == 'avg':
                    mse_vals.append((val[0], m))
                    mae_vals.append((val[1], m))
                else:
                    mse_vals.append((val[0], m))
                    mae_vals.append((val[2], m))
        mse_vals.sort(key=lambda x: x[0])
        mae_vals.sort(key=lambda x: x[0])

        best_mse[k] = mse_vals[0][1] if len(mse_vals) > 0 else None
        second_mse[k] = mse_vals[1][1] if len(mse_vals) > 1 else None

        best_mae[k] = mae_vals[0][1] if len(mae_vals) > 0 else None
        second_mae[k] = mae_vals[1][1] if len(mae_vals) > 1 else None

    # Build LaTeX string
    lines = []
    lines.append(r"\begin{table*}[htbp]")
    lines.append(r"\centering")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append(r"\resizebox{\textwidth}{!}{")
    lines.append(r"\begin{tabular}{lcccccccccc}")
    lines.append(r"\toprule")
    lines.append(r"& \multicolumn{2}{c}{$H = 96$} & \multicolumn{2}{c}{$H = 192$} & \multicolumn{2}{c}{$H = 336$} & \multicolumn{2}{c}{$H = 720$} & \multicolumn{2}{c}{Average} \\")
    lines.append(r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11}")
    lines.append(r"Model & MSE ($\pm$ SD) & MAE ($\pm$ SD) & MSE ($\pm$ SD) & MAE ($\pm$ SD) & MSE ($\pm$ SD) & MAE ($\pm$ SD) & MSE ($\pm$ SD) & MAE ($\pm$ SD) & Mean MSE & Mean MAE \\")
    lines.append(r"\midrule")

    for m in models:
        row_cells = [model_labels[m]]
        for h in horizons:
            val = metrics.get((m, h))
            if val is None:
                row_cells.extend(["--", "--"])
            else:
                mse_m, mse_s, mae_m, mae_s = val
                mse_str = f"{mse_m:.4f} $\\pm$ {mse_s:.4f}"
                mae_str = f"{mae_m:.4f} $\\pm$ {mae_s:.4f}"

                if m == best_mse[h]:
                    mse_str = f"\\textbf{{{mse_str}}}"
                elif m == second_mse[h]:
                    mse_str = f"\\underline{{{mse_str}}}"

                if m == best_mae[h]:
                    mae_str = f"\\textbf{{{mae_str}}}"
                elif m == second_mae[h]:
                    mae_str = f"\\underline{{{mae_str}}}"

                row_cells.extend([mse_str, mae_str])

        # Avg
        avg_val = metrics.get((m, 'avg'))
        if avg_val is None:
            row_cells.extend(["--", "--"])
        else:
            avg_mse, avg_mae = avg_val
            avg_mse_str = f"{avg_mse:.4f}"
            avg_mae_str = f"{avg_mae:.4f}"

            if m == best_mse['avg']:
                avg_mse_str = f"\\textbf{{{avg_mse_str}}}"
            elif m == second_mse['avg']:
                avg_mse_str = f"\\underline{{{avg_mse_str}}}"

            if m == best_mae['avg']:
                avg_mae_str = f"\\textbf{{{avg_mae_str}}}"
            elif m == second_mae['avg']:
                avg_mae_str = f"\\underline{{{avg_mae_str}}}"

            row_cells.extend([avg_mse_str, avg_mae_str])

        lines.append(" & ".join(row_cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)

t1_tex = build_latex_table(
    'ETTh1',
    'tab:table1_etth1',
    r"Comprehensive multi-horizon benchmark comparison on \texttt{ETTh1} ($L=336$, univariate \texttt{OT}) across 5 evaluation seeds ($[2024, 2025, 2026, 2027, 2028]$, Bessel-corrected sample standard deviation $ddof=1$). Best result in each column is in \textbf{bold}; second-best is \underline{underlined}."
)
print("=== TABLE 1 PREVIEW ===")
print(t1_tex[:500])

t2_tex = build_latex_table(
    'ETTh2',
    'tab:table2_etth2',
    r"Comprehensive multi-horizon benchmark comparison on \texttt{ETTh2} ($L=336$, univariate \texttt{OT}) across 5 evaluation seeds ($[2024, 2025, 2026, 2027, 2028]$, Bessel-corrected sample standard deviation $ddof=1$). Best result in each column is in \textbf{bold}; second-best is \underline{underlined}."
)
print("=== TABLE 2 PREVIEW ===")
print(t2_tex[:500])
