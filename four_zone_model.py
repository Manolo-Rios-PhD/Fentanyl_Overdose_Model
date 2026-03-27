
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score

CONCENTRATION_COL = "Fentanyl concentration (ng/mL)"
AGE_COL = "Age"
SEX_COL = "Gender"
CAUSE_COL = "Cause of death"

# These settings reproduce the percentile anchors exactly and give LR-derived
# zones close to the manuscript values for the supplied datasets.
LR_BINS = 81
LR_SMOOTH_WINDOW = 9
LOGIT_C = 1.0


def read_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input file: {path}")


def remove_upper_iqr_outliers(df: pd.DataFrame, concentration_col: str = CONCENTRATION_COL):
    values = pd.to_numeric(df[concentration_col], errors="coerce")
    x = values.dropna().to_numpy()
    q1 = np.percentile(x, 25)
    q3 = np.percentile(x, 75)
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    filtered = df.loc[(values <= upper).fillna(False)].copy()
    return filtered, {"q1": q1, "q3": q3, "iqr": iqr, "upper": upper}


def summarize_distribution(df: pd.DataFrame, concentration_col: str = CONCENTRATION_COL) -> dict:
    x = pd.to_numeric(df[concentration_col], errors="coerce").dropna()
    n = len(x)
    return {
        "N": n,
        "Mean": x.mean(),
        "Median": x.median(),
        "Min": x.min(),
        "Max": x.max(),
        "SD": x.std(ddof=1),
        "SEM": x.std(ddof=1) / np.sqrt(n),
    }


def ecdf(values):
    x = np.sort(np.asarray(values, dtype=float))
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


def rolling_median(arr: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(arr).rolling(window=window, center=True, min_periods=1).median().to_numpy()


def estimate_lr_curve(incidental: np.ndarray, overdose: np.ndarray, bins: int = LR_BINS, smooth_window: int = LR_SMOOTH_WINDOW):
    minimum = min(incidental.min(), overdose.min())
    maximum = max(incidental.max(), overdose.max())
    edges = np.linspace(minimum, maximum, bins + 1)

    inc_counts, _ = np.histogram(incidental, bins=edges)
    od_counts, _ = np.histogram(overdose, bins=edges)

    inc_prob = inc_counts / inc_counts.sum()
    od_prob = od_counts / od_counts.sum()

    lr = (od_prob + 1e-9) / (inc_prob + 1e-9)
    lr = rolling_median(lr, smooth_window)

    return pd.DataFrame(
        {
            "bin_left": edges[:-1],
            "bin_right": edges[1:],
            "bin_center": (edges[:-1] + edges[1:]) / 2,
            "inc_prob": inc_prob,
            "od_prob": od_prob,
            "lr": lr,
        }
    )


def contiguous_regions(mask: np.ndarray):
    regions = []
    start = None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        elif not value and start is not None:
            regions.append((start, i - 1))
            start = None
    if start is not None:
        regions.append((start, len(mask) - 1))
    return regions


def first_local_peak(values: np.ndarray, min_height: float = 2.0):
    for i in range(1, len(values) - 1):
        if values[i] >= min_height and values[i] >= values[i - 1] and values[i] >= values[i + 1]:
            return i
    idx = np.where(values >= min_height)[0]
    return int(idx[0]) if len(idx) else None


def derive_zones(incidental: np.ndarray, overdose: np.ndarray):
    lr_df = estimate_lr_curve(incidental, overdose)

    incidental_anchor = float(np.percentile(overdose, 5))
    overdose_anchor = float(np.percentile(incidental, 95))

    overlap = lr_df.loc[
        (lr_df["bin_right"] >= incidental_anchor) & (lr_df["bin_left"] <= overdose_anchor)
    ].copy()

    equiv_mask = ((overlap["lr"] >= 0.5) & (overlap["lr"] <= 1.5)).to_numpy()
    equiv_regions = contiguous_regions(equiv_mask)

    if equiv_regions:
        region = max(equiv_regions, key=lambda r: r[1] - r[0])
        equiv_low = float(overlap.iloc[region[0]]["bin_left"])
        equiv_high = float(overlap.iloc[region[1]]["bin_right"])
    else:
        equiv_low = np.nan
        equiv_high = np.nan

    candidate = overlap.loc[overlap["bin_left"] >= equiv_high].copy() if not np.isnan(equiv_high) else overlap
    peak_rel_idx = first_local_peak(candidate["lr"].to_numpy(), min_height=2.0)

    if peak_rel_idx is None:
        pdz_low = np.nan
        pdz_high = np.nan
    else:
        peak_row_idx = candidate.index[peak_rel_idx]
        overlap_values = overlap["lr"].to_numpy()
        overlap_indices = overlap.index.to_numpy()
        peak_pos = int(np.where(overlap_indices == peak_row_idx)[0][0])

        left = peak_pos
        right = peak_pos
        while left > 0 and overlap_values[left - 1] > 2.0:
            left -= 1
        while right < len(overlap_values) - 1 and overlap_values[right + 1] > 2.0:
            right += 1

        pdz_low = float(overlap.iloc[left]["bin_left"])
        pdz_high = float(overlap.iloc[right]["bin_right"])

    return {
        "incidental_anchor": incidental_anchor,
        "equivocal_low": equiv_low,
        "equivocal_high": equiv_high,
        "pdz_low": pdz_low,
        "pdz_high": pdz_high,
        "overdose_anchor": overdose_anchor,
    }, lr_df


def plot_ecdf_pair(incidental: np.ndarray, overdose: np.ndarray, zones: dict, overdose_label: str, title: str, outpath: str | Path):
    xi, yi = ecdf(incidental)
    xo, yo = ecdf(overdose)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    line_inc = ax.plot(xi, yi * 100, label="Incidental/Therapeutic", linewidth=2)[0]
    line_od = ax.plot(xo, yo * 100, label=overdose_label, linewidth=2)[0]

    ax.axvline(np.median(incidental), linestyle=":", linewidth=1.5, color=line_inc.get_color())
    ax.axvline(np.median(overdose), linestyle=":", linewidth=1.5, color=line_od.get_color())

    x_min = min(xi.min(), xo.min())
    x_max = max(xi.max(), xo.max())

    ax.axvspan(x_min, zones["incidental_anchor"], alpha=0.12)
    if not np.isnan(zones["equivocal_low"]):
        ax.axvspan(zones["equivocal_low"], zones["equivocal_high"], alpha=0.12)
    if not np.isnan(zones["pdz_low"]):
        ax.axvspan(zones["pdz_low"], zones["pdz_high"], alpha=0.12)
    ax.axvspan(zones["overdose_anchor"], x_max, alpha=0.12)

    ax.set_xlabel("Fentanyl concentration (ng/mL)")
    ax.set_ylabel("Percentage of Cases")
    ax.set_title(title)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def plot_lr_curve(lr_df: pd.DataFrame, zones: dict, title: str, outpath: str | Path):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.plot(lr_df["bin_center"], lr_df["lr"], linewidth=2)
    for y, linestyle in [(1.0, "--"), (0.5, ":"), (1.5, ":"), (2.0, ":")]:
        ax.axhline(y, linestyle=linestyle, linewidth=1)

    if not np.isnan(zones["equivocal_low"]):
        ax.axvspan(zones["equivocal_low"], zones["equivocal_high"], alpha=0.12)
    if not np.isnan(zones["pdz_low"]):
        ax.axvspan(zones["pdz_low"], zones["pdz_high"], alpha=0.12)

    ax.set_xlabel("Fentanyl concentration (ng/mL)")
    ax.set_ylabel("Likelihood Ratio")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def extract_drug_classes_from_cause(cause: pd.Series) -> pd.DataFrame:
    s = cause.fillna("").astype(str).str.lower()
    return pd.DataFrame(
        {
            "benzodiazepines": s.str.contains(r"benz|alpraz|diazep|clonaz|loraz|temaz|flubrom|bromazol|etizol|midazol", regex=True).astype(int),
            "alcohol": s.str.contains(r"ethanol|alcohol", regex=True).astype(int),
            "xylazine": s.str.contains(r"xylazine", regex=True).astype(int),
            "stimulants": s.str.contains(r"methamphetamine|amphetamine|cocaine|methylphenidate|cathinone", regex=True).astype(int),
            "other_opioids": s.str.contains(r"heroin|morphine|oxycod|hydrocod|hydromorphone|oxymorphone|codeine|tramadol|buprenorph|methadone|kratom|opium|carfentanil", regex=True).astype(int),
        },
        index=cause.index,
    )


def fit_logistic_model(features: pd.DataFrame, y: pd.Series, c_value: float = LOGIT_C):
    X = features.dropna().copy()
    yy = y.loc[X.index].astype(int)

    clf = LogisticRegression(max_iter=10000, C=c_value, solver="lbfgs")
    clf.fit(X, yy)

    probs = clf.predict_proba(X)[:, 1]
    auc_value = roc_auc_score(yy, probs)
    fpr, tpr, _ = roc_curve(yy, probs)

    coef_table = pd.DataFrame(
        {
            "Predictor": ["Intercept"] + list(X.columns),
            "Beta": np.r_[clf.intercept_[0], clf.coef_[0]],
        }
    )
    coef_table["Odds Ratio"] = np.exp(coef_table["Beta"])
    return clf, coef_table, auc_value, fpr, tpr, len(X)


def run_full_analysis(incidental_path: str | Path, fentanyl_only_path: str | Path, polysub_path: str | Path, output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    inc_raw = read_dataset(incidental_path)
    fo_raw = read_dataset(fentanyl_only_path)
    ps_raw = read_dataset(polysub_path)

    inc, inc_params = remove_upper_iqr_outliers(inc_raw)
    fo, fo_params = remove_upper_iqr_outliers(fo_raw)
    ps, ps_params = remove_upper_iqr_outliers(ps_raw)

    summary = pd.DataFrame(
        [
            {"Group": "Incidental/Therapeutic", **summarize_distribution(inc)},
            {"Group": "Fentanyl-only", **summarize_distribution(fo)},
            {"Group": "Polysubstance", **summarize_distribution(ps)},
        ]
    )
    summary.to_csv(output_dir / "descriptive_statistics_filtered.csv", index=False)

    zone_rows = []
    text_lines = []

    for key, overdose_df, overdose_label in [
        ("fentanyl_only", fo, "Fentanyl-only overdose"),
        ("polysubstance", ps, "Polysubstance overdose"),
    ]:
        inc_vals = pd.to_numeric(inc[CONCENTRATION_COL], errors="coerce").dropna().to_numpy()
        od_vals = pd.to_numeric(overdose_df[CONCENTRATION_COL], errors="coerce").dropna().to_numpy()

        zones, lr_df = derive_zones(inc_vals, od_vals)
        mw = mannwhitneyu(inc_vals, od_vals, alternative="two-sided")

        pd.DataFrame([zones]).to_csv(output_dir / f"{key}_zones.csv", index=False)
        lr_df.to_csv(output_dir / f"{key}_lr_curve.csv", index=False)

        plot_ecdf_pair(
            inc_vals,
            od_vals,
            zones,
            overdose_label=overdose_label,
            title=f"Incidental vs {overdose_label}",
            outpath=output_dir / f"{key}_ecdf.png",
        )
        plot_lr_curve(
            lr_df,
            zones,
            title=f"Incidental vs {overdose_label} likelihood ratios",
            outpath=output_dir / f"{key}_lr.png",
        )

        zone_rows.extend(
            [
                {"Comparison": key, "Zone": "Incidental/Therapeutic", "Low": -np.inf, "High": zones["incidental_anchor"]},
                {"Comparison": key, "Zone": "Equivocal", "Low": zones["equivocal_low"], "High": zones["equivocal_high"]},
                {"Comparison": key, "Zone": "PDZ", "Low": zones["pdz_low"], "High": zones["pdz_high"]},
                {"Comparison": key, "Zone": "Overdose", "Low": zones["overdose_anchor"], "High": np.inf},
            ]
        )
        text_lines.append(f"{key}: {zones}, Mann-Whitney U={mw.statistic:.2f}, p={mw.pvalue:.6g}")

    pd.DataFrame(zone_rows).to_csv(output_dir / "zone_summary.csv", index=False)

    combined = pd.concat(
        [
            inc.assign(overdose=0),
            fo.assign(overdose=1),
            ps.assign(overdose=1),
        ],
        ignore_index=True,
    )
    combined[CONCENTRATION_COL] = pd.to_numeric(combined[CONCENTRATION_COL], errors="coerce")
    combined = combined.loc[combined[CONCENTRATION_COL] > 0].copy()
    combined["sex_binary"] = combined[SEX_COL].str.lower().map({"male": 1, "female": 0})
    drugs = extract_drug_classes_from_cause(combined[CAUSE_COL])
    y = combined["overdose"].astype(int)

    feature_sets = {
        "Model 1 - Concentration only": pd.DataFrame(
            {"log_fentanyl_concentration": np.log(combined[CONCENTRATION_COL])},
            index=combined.index,
        ),
        "Model 2 - Concentration + demographics": pd.DataFrame(
            {
                "log_fentanyl_concentration": np.log(combined[CONCENTRATION_COL]),
                "age": combined[AGE_COL],
                "sex": combined["sex_binary"],
            },
            index=combined.index,
        ),
        "Model 3 - Concentration + drugs": pd.concat(
            [
                pd.DataFrame({"log_fentanyl_concentration": np.log(combined[CONCENTRATION_COL])}, index=combined.index),
                drugs,
            ],
            axis=1,
        ),
        "Model 4 - Full model": pd.concat(
            [
                pd.DataFrame(
                    {
                        "log_fentanyl_concentration": np.log(combined[CONCENTRATION_COL]),
                        "age": combined[AGE_COL],
                        "sex": combined["sex_binary"],
                    },
                    index=combined.index,
                ),
                drugs,
            ],
            axis=1,
        ),
    }

    model_results = {}
    auc_rows = []

    for model_name, features in feature_sets.items():
        clf, coef_table, auc_value, fpr, tpr, n = fit_logistic_model(features, y, c_value=LOGIT_C)
        model_results[model_name] = {"auc": auc_value, "fpr": fpr, "tpr": tpr}
        coef_table.to_csv(
            output_dir / f"{model_name.replace(' ', '_').replace('+', 'plus').replace('-', '').replace('/', '_')}_coefficients.csv",
            index=False,
        )
        auc_rows.append({"Model": model_name, "AUC": auc_value, "N": n})

    auc_df = pd.DataFrame(auc_rows)
    auc_df.to_csv(output_dir / "logistic_model_auc_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 6.5), dpi=300)
    for model_name, result in model_results.items():
        ax.plot(result["fpr"], result["tpr"], linewidth=2, label=f"{model_name} (AUC={result['auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves for Logistic Models")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "roc_models.png", bbox_inches="tight")
    plt.close(fig)

    report = {
        "outlier_thresholds": {
            "incidental": inc_params,
            "fentanyl_only": fo_params,
            "polysubstance": ps_params,
        },
        "descriptive_statistics_filtered": summary.to_dict(orient="records"),
        "auc_summary": auc_df.to_dict(orient="records"),
    }
    (output_dir / "analysis_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "analysis_summary.txt").write_text("\n".join(text_lines), encoding="utf-8")


if __name__ == "__main__":
    run_full_analysis(
        incidental_path="femoral_non_drug_deaths.xlsx",
        fentanyl_only_path="femoral_fentanyl_only_cases.xlsx",
        polysub_path="femoral_fentanyl_polydrug_deaths.xlsx",
        output_dir="four_zone_results",
    )
