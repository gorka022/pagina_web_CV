"""
Genera las figuras de la web a partir del código y los datos de cada proyecto
(public/code/*). Ejecutar desde la raíz del repo:

    python scripts/make_figures.py

Salida: public/images/figures/*.webp
"""

import sys

sys.dont_write_bytecode = True  # no dejar __pycache__ en public/code
from datetime import datetime
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "public" / "code"
OUT = ROOT / "public" / "images" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Paleta de la web
NAVY = "#1e3a5f"
BRASS = "#bfa36b"
INK = "#0f172a"
MUTED = "#64748b"
NIGHT = "#020617"
PAPER = "#f1f5f9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "legend.frameon": False,
})


def save(fig, name, facecolor=PAPER, autocrop=False):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=facecolor, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    if autocrop:  # recorta el fondo vacío que deja el eje 3D
        bg = Image.new("RGB", img.size, facecolor)
        from PIL import ImageChops
        diff = ImageChops.difference(img, bg).convert("L").point(lambda p: 255 if p > 18 else 0)
        l, t, r, b = diff.getbbox()
        pad = 40
        img = img.crop((max(l - pad, 0), max(t - pad, 0), min(r + pad, img.width), min(b + pad, img.height)))
    path = OUT / f"{name}.webp"
    img.save(path, "WEBP", quality=86, method=6)
    print(f"  {path.relative_to(ROOT)}  {img.size[0]}x{img.size[1]}")


def tenor_to_years(label):
    s = str(label).strip()
    if "Yr" in s:
        return float(s.replace("Yr", ""))
    if "Mo" in s:
        return float(s.replace("Mo", "")) / 12.0
    return float(s)


# ---------------------------------------------------------------------------
# 1. Superficie de volatilidad normal (cap Euribor) — imagen de portada
# ---------------------------------------------------------------------------
def vol_surface():
    xls = CODE / "interest_rates" / "data" / "Datos_Ejercicio_1.xlsx"
    df = pd.read_excel(xls, sheet_name="Normal Volatility", header=3, usecols="D:S", index_col=0)
    df = df.drop(columns=["ATM"], errors="ignore")
    df.columns = pd.to_numeric(df.columns)
    df.index = [tenor_to_years(i) for i in df.index]
    df = df.dropna(how="all").dropna(axis=1, how="all")

    K, T = np.meshgrid(df.columns.values * 100, df.index.values)
    V = df.values.astype(float)

    cmap = LinearSegmentedColormap.from_list("brass", ["#16263d", NAVY, "#8a7748", BRASS, "#f3e6c4"])
    fig = plt.figure(figsize=(10, 9), facecolor=NIGHT)
    ax = fig.add_subplot(projection="3d", facecolor=NIGHT)
    ax.plot_surface(K, T, V, cmap=cmap, rstride=1, cstride=1, linewidth=0.35,
                    edgecolor=(0.0, 0.0, 0.0, 0.35), antialiased=True)
    ax.view_init(elev=24, azim=-128)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0, 0, 0, 0))
        axis.line.set_color("#334155")
        axis._axinfo["grid"]["color"] = (1, 1, 1, 0.06)
        axis.label.set_color("#94a3b8")
    ax.tick_params(colors="#64748b", labelsize=9)
    ax.set_xlabel("Strike (%)", labelpad=8)
    ax.set_ylabel("Maturity (years)", labelpad=8)
    ax.set_zlabel("Normal vol (bp)", labelpad=4)
    ax.set_box_aspect((1.15, 1.15, 0.75), zoom=0.92)
    save(fig, "vol-surface", facecolor=NIGHT, autocrop=True)


# ---------------------------------------------------------------------------
# 2. Tipos forward Euribor 6M frente al strike del cap (proyecto de tipos)
# ---------------------------------------------------------------------------
def forward_curve():
    sys.path.insert(0, str(CODE / "interest_rates"))
    from basics.bussiness_calendar import apply_spot_lag
    from product.interest_rate.interest_rate_swap import InterestRateSwap
    from underlying.interest_rate.interest_rate_curve import InterestRateCurve

    xls = CODE / "interest_rates" / "data" / "Datos_Ejercicio_1.xlsx"
    valuation = datetime(2018, 12, 31)
    start = apply_spot_lag(valuation, spot_lag_days=2)

    d6 = pd.read_excel(xls, header=2, usecols="B:H").dropna(how="all")
    dates = pd.to_datetime(d6.iloc[:, 0]).tolist()
    dfs = d6.iloc[:, 5].tolist()
    if valuation not in dates:
        dates.insert(0, valuation)
        dfs.insert(0, 1.0)
    curve = InterestRateCurve(start_date=valuation, end_dates=dates, discount_factors=dfs,
                              interpolation="log-linear", day_count="Act/365")
    swap = InterestRateSwap(start_date=start, maturity_years=20, notional=10_000_000,
                            fixed_rate=0.024215, fixed_freq_months=12, fixed_day_count="30E360",
                            float_freq_months=6, float_day_count="act360")
    strike = 0.015133
    starts = [c.start_date for c in swap.floating_leg]
    ends = [c.end_date for c in swap.floating_leg]
    fwd = np.array([curve.forward_rate(s, e, "act360") * 100 for s, e in zip(starts, ends)])
    yrs = np.array([(s - valuation).days / 365.0 for s in starts])

    fig, ax = plt.subplots(figsize=(10, 6.25), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    ax.fill_between(yrs, fwd, strike * 100, where=fwd > strike * 100, color=BRASS, alpha=0.35,
                    linewidth=0, label="Caplets in the money")
    ax.plot(yrs, fwd, color=NAVY, linewidth=2.6, label="Euribor 6M forward")
    ax.axhline(strike * 100, color=INK, linewidth=1.4, linestyle=(0, (5, 4)), label=f"Cap strike {strike:.2%}")
    ax.set_xlabel("Years from valuation date (31 Dec 2018)")
    ax.set_ylabel("Rate (%)")
    ax.legend(loc="upper left")
    save(fig, "forward-curve")


# ---------------------------------------------------------------------------
# 3. Trayectorias Monte Carlo con barrera (proyecto de opciones exóticas)
# ---------------------------------------------------------------------------
def monte_carlo():
    sys.path.insert(0, str(CODE / "option_pricing"))
    from my_stochastic_processes import simulate_geometric_brownian_motion

    times = np.linspace(0, 1, 253)
    S0, r, sigma, barrier = 100.0, 0.03, 0.25, 130.0
    S = simulate_geometric_brownian_motion(times, S0, r, sigma, n_trajectories=60, seed=7)
    knocked = (S >= barrier).any(axis=1)

    fig, ax = plt.subplots(figsize=(10, 6.25), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    for path, k in zip(S, knocked):
        if k:
            ax.plot(times, path, color=MUTED, alpha=0.45, linewidth=1)
    for path, k in zip(S, knocked):
        if not k:
            ax.plot(times, path, color=NAVY, alpha=0.75, linewidth=1.2)
    ax.axhline(barrier, color=BRASS, linewidth=2.6)
    ax.text(0.01, barrier + 2, f"Up-and-out barrier at {barrier:.0f}", color=INK, fontsize=12)
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Underlying price")
    ax.set_xlim(0, 1)
    save(fig, "monte-carlo")


# ---------------------------------------------------------------------------
# 5. Rentabilidades diarias de las cuatro empresas y el S&P 500 (CoVaR)
# ---------------------------------------------------------------------------
def systemic_returns():
    df = pd.read_excel(CODE / "systemic_risk" / "JPMorganChase_Progressive_NVIDIA_NextEra.xlsx", sheet_name="Hoja1")
    df = df.set_index("Date")[["JPM", "PGR", "NVDA", "NEE", "SP500"]]
    ret = 100 * np.log(df).diff().dropna()
    labels = {"SP500": "S&P 500", "JPM": "JPMorgan", "PGR": "Progressive", "NVDA": "NVIDIA", "NEE": "NextEra"}
    order = ["SP500", "JPM", "PGR", "NVDA", "NEE"]

    fig, axes = plt.subplots(len(order), 1, figsize=(10, 6.25), facecolor=PAPER, sharex=True)
    for ax, col in zip(axes, order):
        ax.set_facecolor(PAPER)
        ax.axvspan(pd.Timestamp("2020-02-20"), pd.Timestamp("2020-04-30"), color=BRASS, alpha=0.3, linewidth=0)
        ax.plot(ret.index, ret[col], color=NAVY if col != "SP500" else INK, linewidth=0.6)
        ax.set_ylim(-25, 25)
        ax.set_yticks([-20, 0, 20])
        ax.text(0.005, 0.86, labels[col], transform=ax.transAxes, color=INK, fontsize=12, va="top")
    axes[-1].set_xlabel("Daily log returns (%). Shaded: COVID-19 crash, Feb–Apr 2020")
    fig.subplots_adjust(hspace=0.12)
    save(fig, "systemic-returns")


# ---------------------------------------------------------------------------
# 6. Frontera eficiente (proyecto de carteras; descarga precios con yfinance)
# ---------------------------------------------------------------------------
def efficient_frontier():
    sys.path.insert(0, str(CODE / "efficient_frontier"))
    import functions as pf

    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN"]
    end = datetime(2026, 11, 30)
    start = datetime(2021, 11, 30)
    rf = 0.02
    returns = pf.fetch_data(tickers, start, end)
    mu = returns.mean() * 252
    cov = returns.cov() * 252
    n = len(tickers)
    np.random.seed(11)
    cloud = pf.generate_random_portfolios(4000, mu, cov, rf, n)
    fy, fx = pf.calculate_efficient_frontier(mu, cov, n, mu.min(), mu.max())
    ms = pf.optimize_sharpe_ratio(mu, cov, rf, n)
    ms_r, ms_s = pf.calculate_portfolio_performance(ms.x, mu, cov)
    mv = pf.minimize_portfolio_volatility(mu, cov, n)
    mv_r, mv_s = pf.calculate_portfolio_performance(mv.x, mu, cov)

    cmap = LinearSegmentedColormap.from_list("navy", ["#cbd5e1", "#829ab1", NAVY])
    fig, ax = plt.subplots(figsize=(10, 6.25), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    ax.scatter(cloud[0] * 100, cloud[1] * 100, c=cloud[2], cmap=cmap, s=7, linewidths=0)
    ax.plot(np.array(fx) * 100, np.array(fy) * 100, color=INK, linewidth=2.2, label="Efficient frontier")
    ax.scatter([ms_s * 100], [ms_r * 100], s=170, color=BRASS, zorder=5, label="Max Sharpe")
    ax.scatter([mv_s * 100], [mv_r * 100], s=170, color=NAVY, edgecolor="white", zorder=5, label="Min volatility")
    ax.set_xlabel("Annual volatility (%)")
    ax.set_ylabel("Expected annual return (%)")
    ax.legend(loc="lower right")
    save(fig, "efficient-frontier")


if __name__ == "__main__":
    for job in (forward_curve, monte_carlo, systemic_returns, efficient_frontier):
        print(job.__name__)
        try:
            job()
        except Exception as exc:  # una figura fallida no bloquea las demás
            print(f"  FAILED: {exc!r}")
