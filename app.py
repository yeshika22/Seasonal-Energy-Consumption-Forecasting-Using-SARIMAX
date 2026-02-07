import os
import uuid
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, render_template, request
from sklearn.metrics import mean_absolute_error, mean_squared_error

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings("ignore")

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "static", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".csv"}

def allowed_file(filename: str) -> bool:
    _, ext = os.path.splitext(filename.lower())
    return ext in ALLOWED_EXTENSIONS

def safe_mape(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

def savefig(name: str) -> str:
    path = os.path.join(PLOTS_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
    return f"plots/{name}"

def find_date_col(df: pd.DataFrame) -> str:
    candidates = ["Date", "Datetime", "Month", "date", "datetime", "ds", "timestamp", "Time", "time"]
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: try first few columns
    for c in df.columns[:6]:
        parsed = pd.to_datetime(df[c], errors="coerce")
        if parsed.notna().mean() > 0.7:
            return c
    raise ValueError("Date column not found. Add a column named Date/Datetime (or similar).")

def find_target_col(df: pd.DataFrame, date_col: str) -> str:
    candidates = ["Consumption", "consumption", "Load", "load", "Demand", "demand", "Value", "value", "Sales", "sales", "y"]
    for c in candidates:
        if c in df.columns and c != date_col:
            return c
    # fallback: first numeric column not date
    num_cols = df.drop(columns=[date_col], errors="ignore").select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        raise ValueError("Target column not found. Include a numeric column like Consumption/Demand/Load.")
    return num_cols[0]

def clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
    # make numeric strings usable
    for c in df.columns:
        if df[c].dtype == "object":
            # try convert if looks numeric
            conv = pd.to_numeric(df[c], errors="coerce")
            # accept if conversion works for many rows
            if conv.notna().mean() > 0.6:
                df[c] = conv
    return df

def to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    # If daily/irregular/many per month -> resample monthly mean (safe for most datasets)
    if len(df) < 3:
        return df
    inferred = pd.infer_freq(df.index)
    # if not strictly monthly
    if inferred not in ("MS", "M"):
        df = df.resample("MS").mean(numeric_only=True)
    else:
        df = df.asfreq("MS")
    return df

def parse_and_prepare(file):
    df = pd.read_csv(file)
    df = clean_numeric(df)

    date_col = find_date_col(df)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).set_index(date_col)

    df = to_monthly(df)

    # after resample, ensure we still have columns
    # figure out target from original df columns
    tmp = df.reset_index()
    target_col = find_target_col(tmp, tmp.columns[0])

    # if target not present due to resample numeric-only, re-pick
    if target_col not in df.columns:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            raise ValueError("No numeric columns after resampling. Check your CSV values.")
        target_col = num_cols[0]

    # exog columns = other numeric columns
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exog_cols = [c for c in num_cols if c != target_col]

    # fill missing
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    for c in exog_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.interpolate(limit_direction="both")

    df = df.dropna(subset=[target_col])

    if len(df) < 24:
        raise ValueError("At least 24 months of data required (2 years) for seasonality (s=12).")

    return df, target_col, exog_cols

def metrics(y_true, y_hat):
    mae = mean_absolute_error(y_true, y_hat)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_hat)))
    mape = safe_mape(y_true, y_hat)
    return {"MAE": float(mae), "RMSE": rmse, "MAPE": mape}

def make_basic_plots(df, target_col, exog_cols, uid):
    plots = {}

    # Trend + rolling
    plt.figure(figsize=(12,5))
    plt.plot(df[target_col], label="Target")
    plt.plot(df[target_col].rolling(3, min_periods=1).mean(), label="3-Month Rolling Mean")
    plt.title(f"{target_col} Trend")
    plt.xlabel("Date")
    plt.ylabel(target_col)
    plt.legend()
    plots["trend"] = savefig(f"trend_{uid}.png")

    # Monthly seasonality boxplot
    tmp = df.copy()
    tmp["Month"] = tmp.index.month
    plt.figure(figsize=(12,5))
    data = [tmp.loc[tmp["Month"] == m, target_col].values for m in range(1, 13)]
    plt.boxplot(data, labels=[str(m) for m in range(1, 13)], showfliers=False)
    plt.title("Seasonality by Month (Boxplot)")
    plt.xlabel("Month")
    plt.ylabel(target_col)
    plots["month_box"] = savefig(f"month_box_{uid}.png")

    # Decomposition
    try:
        decomp = seasonal_decompose(df[target_col], model="additive", period=12)
        plt.figure(figsize=(12,8))
        plt.subplot(4,1,1); plt.plot(decomp.observed); plt.ylabel("Observed"); plt.title("Seasonal Decomposition")
        plt.subplot(4,1,2); plt.plot(decomp.trend); plt.ylabel("Trend")
        plt.subplot(4,1,3); plt.plot(decomp.seasonal); plt.ylabel("Seasonal")
        plt.subplot(4,1,4); plt.plot(decomp.resid); plt.ylabel("Residual"); plt.xlabel("Date")
        plots["decomp"] = savefig(f"decomp_{uid}.png")
    except Exception:
        plots["decomp"] = None

    # Correlation heatmap (numeric)
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] >= 2:
        corr = num.corr(numeric_only=True)
        plt.figure(figsize=(8,6.5))
        plt.imshow(corr.values, aspect="auto")
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
        plt.yticks(range(len(corr.index)), corr.index)
        plt.title("Correlation Heatmap")
        for r in range(corr.shape[0]):
            for c in range(corr.shape[1]):
                plt.text(c, r, f"{corr.values[r,c]:.2f}", ha="center", va="center", fontsize=9)
        plots["corr"] = savefig(f"corr_{uid}.png")
    else:
        plots["corr"] = None

    # Scatter plots for exog vs target (up to 4)
    for i, c in enumerate(exog_cols[:4]):
        plt.figure(figsize=(7.5,5.5))
        plt.scatter(df[c], df[target_col], alpha=0.75)
        plt.title(f"{target_col} vs {c}")
        plt.xlabel(c)
        plt.ylabel(target_col)
        plots[f"scatter_{i+1}"] = savefig(f"scatter_{i+1}_{uid}.png")

    return plots

def fit_models(df, target_col, exog_cols):
    y = df[target_col].astype(float)
    exog = df[exog_cols].astype(float) if exog_cols else None

    split = int(len(df) * 0.8)
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    exog_train = exog.iloc[:split] if exog_cols else None
    exog_test = exog.iloc[split:] if exog_cols else None

    sarima = SARIMAX(
        y_train,
        order=(1,1,1),
        seasonal_order=(1,1,1,12),
        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit(disp=False)

    sarima_fc = sarima.get_forecast(steps=len(y_test))
    sarima_pred = sarima_fc.predicted_mean
    sarima_ci = sarima_fc.conf_int()

    sarimax = None
    sarimax_pred = None
    sarimax_ci = None

    if exog_cols:
        sarimax = SARIMAX(
            y_train,
            exog=exog_train,
            order=(1,1,1),
            seasonal_order=(1,1,1,12),
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False)
        sarimax_fc = sarimax.get_forecast(steps=len(y_test), exog=exog_test)
        sarimax_pred = sarimax_fc.predicted_mean
        sarimax_ci = sarimax_fc.conf_int()

    return y_train, y_test, sarima, sarima_pred, sarima_ci, sarimax, sarimax_pred, sarimax_ci

def make_forecast_and_residual_plots(y_train, y_test, sarima_pred, sarima_ci, sarimax_pred, sarimax_ci, best_fit, uid):
    plots = {}

    # SARIMA forecast with CI
    plt.figure(figsize=(12,5))
    plt.plot(y_train, label="Train")
    plt.plot(y_test, label="Test")
    plt.plot(sarima_pred.index, sarima_pred.values, label="SARIMA Forecast")
    plt.fill_between(sarima_ci.index, sarima_ci.iloc[:,0], sarima_ci.iloc[:,1], alpha=0.18)
    plt.title("SARIMA Forecast (with CI)")
    plt.legend()
    plots["sarima_fc"] = savefig(f"sarima_fc_{uid}.png")

    # SARIMAX forecast with CI (if exists)
    if sarimax_pred is not None:
        plt.figure(figsize=(12,5))
        plt.plot(y_train, label="Train")
        plt.plot(y_test, label="Test")
        plt.plot(sarimax_pred.index, sarimax_pred.values, label="SARIMAX Forecast")
        plt.fill_between(sarimax_ci.index, sarimax_ci.iloc[:,0], sarimax_ci.iloc[:,1], alpha=0.18)
        plt.title("SARIMAX Forecast (with CI)")
        plt.legend()
        plots["sarimax_fc"] = savefig(f"sarimax_fc_{uid}.png")
    else:
        plots["sarimax_fc"] = None

    resid = best_fit.resid.dropna()

    # Residual series
    plt.figure(figsize=(12,4.8))
    plt.plot(resid)
    plt.title("Residuals Over Time")
    plt.xlabel("Date")
    plt.ylabel("Residual")
    plots["resid_ts"] = savefig(f"resid_ts_{uid}.png")

    # Residual histogram
    plt.figure(figsize=(12,4.8))
    plt.hist(resid.values, bins=22)
    plt.title("Residual Distribution")
    plt.xlabel("Residual")
    plt.ylabel("Frequency")
    plots["resid_hist"] = savefig(f"resid_hist_{uid}.png")

    # Residual ACF / PACF
    plt.figure(figsize=(12,4.8))
    plot_acf(resid, lags=min(24, max(8, len(resid)//2)))
    plt.title("Residual ACF")
    plots["acf"] = savefig(f"acf_{uid}.png")

    plt.figure(figsize=(12,4.8))
    plot_pacf(resid, lags=min(24, max(8, len(resid)//2)), method="ywm")
    plt.title("Residual PACF")
    plots["pacf"] = savefig(f"pacf_{uid}.png")

    # QQ plot (no scipy needed; use statsmodels if present)
    try:
        from statsmodels.graphics.gofplots import qqplot
        plt.figure(figsize=(6.8,6.2))
        qqplot(resid, line="s")
        plt.title("Residual QQ Plot")
        plots["qq"] = savefig(f"qq_{uid}.png")
    except Exception:
        plots["qq"] = None

    # Ljung-Box p-value at lag 12
    try:
        lb = acorr_ljungbox(resid, lags=[12], return_df=True)
        lb_p = float(lb["lb_pvalue"].iloc[0])
    except Exception:
        lb_p = np.nan

    return plots, lb_p

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    file = request.files.get("dataset")
    if not file or file.filename.strip() == "":
        return render_template("index.html", error="Please choose a CSV file.")

    if not allowed_file(file.filename):
        return render_template("index.html", error="Only .csv files are allowed.")

    try:
        df, target_col, exog_cols = parse_and_prepare(file)

        uid = uuid.uuid4().hex[:10]

        basic_plots = make_basic_plots(df, target_col, exog_cols, uid)

        y_train, y_test, sarima_fit, sarima_pred, sarima_ci, sarimax_fit, sarimax_pred, sarimax_ci = fit_models(df, target_col, exog_cols)

        best_fit = sarimax_fit if sarimax_fit is not None else sarima_fit
        fr_plots, lb_p = make_forecast_and_residual_plots(
            y_train, y_test, sarima_pred, sarima_ci, sarimax_pred, sarimax_ci, best_fit, uid
        )

        out = {
            "sarima_metrics": metrics(y_test, sarima_pred),
            "sarimax_metrics": (metrics(y_test, sarimax_pred) if sarimax_pred is not None else None),
            "lb_p": lb_p,
            "exog_cols": exog_cols,
            "plots": {**basic_plots, **fr_plots},
        }

        # For table preview
        preview = df.reset_index().tail(12).to_dict(orient="records")

        return render_template("result.html", target_col=target_col, preview=preview, out=out)
    except Exception as e:
        return render_template("index.html", error=str(e))

if __name__ == "__main__":
    app.run(debug=True)