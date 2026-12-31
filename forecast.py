"""Which forecast should a pharmacy trust, and does a better forecast mean fewer stockouts?

Run:  python forecast.py      (about 2 minutes)
"""
import json, logging, warnings
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
for n in ("prophet", "cmdstanpy"): logging.getLogger(n).setLevel(logging.ERROR)

NAMES = {"M01AB": "Anti-inflammatory (acetic acid)", "M01AE": "Anti-inflammatory (propionic acid)",
         "N02BA": "Aspirin-type painkillers", "N02BE": "Paracetamol-type painkillers",
         "N05B": "Anti-anxiety", "N05C": "Sleeping pills", "R03": "Asthma and airway", "R06": "Allergy"}
H, TEST_WEEKS = 4, 52


def load():
    d = pd.read_csv("data/salesdaily.csv")
    d["date"] = pd.to_datetime(d["datum"], format="%m/%d/%Y")
    w = d.set_index("date")[list(NAMES)].resample("W-SUN").agg(["sum", "count"])
    full = w.xs("count", axis=1, level=1).iloc[:, 0] == 7      # drop part-weeks at the edges
    return w.xs("sum", axis=1, level=1)[full]


# ---------- Forecasts. Each takes past sales and returns the next h weeks. ----------
def last_week(y, h): return np.repeat(y.iloc[-1], h)
def moving_avg(y, h): return np.repeat(y.iloc[-8:].mean(), h)
def last_year(y, h): return y.iloc[-52:-52 + h].values
def smoothing(y, h):
    return ExponentialSmoothing(y.values, trend=None, seasonal=None).fit().forecast(h)
def fourier(t): return np.column_stack([f(2 * np.pi * k * t / 52.18) for k in (1, 2) for f in (np.sin, np.cos)])
def arima(y, h):
    t = np.arange(len(y) + h)
    m = SARIMAX(y.values, exog=fourier(t[:-h]), order=(1, 0, 1), trend="c").fit(disp=False)
    return m.forecast(h, exog=fourier(t[-h:]))
def prophet(y, h):
    from prophet import Prophet
    m = Prophet(weekly_seasonality=False, daily_seasonality=False, yearly_seasonality=True)
    m.fit(pd.DataFrame({"ds": y.index, "y": y.values}))
    return m.predict(m.make_future_dataframe(h, freq="W-SUN"))["yhat"].values[-h:]
METHODS = {"Last week": last_week, "8-week average": moving_avg, "Same weeks last year": last_year,
           "Exponential smoothing": smoothing, "ARIMA + yearly cycle": arima, "Prophet": prophet}


def boosting(w, h):
    """One model for all medicines, on sales scaled by each medicine's recent level."""
    def feats(y, i):
        lvl = y[i - 26:i].mean() + 1e-9
        return lvl, [*(y[i - 4:i] / lvl), y[i - 8:i].mean() / lvl, y[i - 13:i].mean() / lvl]
    X, Y = [], []
    for j, c in enumerate(w):
        y = w[c].values
        for i in range(60, len(y) - h + 1):
            lvl, f = feats(y, i)
            for s in range(h):
                X.append([j, s, w.index[i + s].dayofyear if i + s < len(y) else 0, y[i + s - 52] / lvl, *f]); Y.append(y[i + s] / lvl)
    m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, learning_rate=0.05, random_state=0).fit(X, Y)
    out = {}
    for j, c in enumerate(w):
        y = w[c].values; lvl, f = feats(y, len(y))
        fut = [(w.index[-1] + pd.Timedelta(weeks=s + 1)).dayofyear for s in range(h)]
        out[c] = m.predict([[j, s, fut[s], y[len(y) + s - 52] / lvl, *f] for s in range(h)]) * lvl
    return out


def wape(e, y): return np.abs(e).sum() / np.abs(y).sum()


def backtest(w):
    """Forecast 4 weeks ahead, 13 times, moving forward. Each forecast sees only the past."""
    rows = []
    for o in range(len(w) - TEST_WEEKS, len(w) - H + 1, H):
        past, future = w.iloc[:o], w.iloc[o:o + H]
        preds = {n: {c: f(past[c], H) for c in w} for n, f in METHODS.items()}
        preds["Gradient boosting"] = boosting(past, H)
        # A plain average of three different kinds of forecast.
        preds["Average of three"] = {c: np.mean([preds[k][c] for k in ("Exponential smoothing", "ARIMA + yearly cycle", "Gradient boosting")], axis=0) for c in w}
        for n, p in preds.items():
            for c in w:
                for s in range(H):
                    rows.append((n, c, o, s + 1, future[c].iloc[s], max(0, p[c][s])))
    return pd.DataFrame(rows, columns=["method", "drug", "origin", "step", "actual", "pred"])


def two_week_forecasts(w, method):
    """Next-two-weeks forecast at every week of the last two years, using only earlier sales."""
    n = len(w)
    return {c: {i: max(0, METHODS[method](w[c].iloc[:i], 2).sum()) for i in range(n - TEST_WEEKS - 54, n)} for c in w}


def simulate_stock(w, two, target):
    """Order every week; goods arrive one week later, so stock must cover two weeks of demand.
    The safety margin comes from the same method's own errors in the year BEFORE the test."""
    out, start = [], len(w) - TEST_WEEKS
    for c in w:
        y, f = w[c], two[c]
        past_err = [y.iloc[i:i + 2].sum() - f[i] for i in range(start - 54, start - 2)]
        safety = np.quantile(past_err, target); stock = f[start] + safety
        for i in range(start, len(w)):
            order = max(0, f[i] + safety - stock)            # decided before this week's sales
            d = y.iloc[i]; sold = min(stock, d)
            out.append((c, d, sold, max(0, stock - d) / y.iloc[start - 52:start].mean()))
            stock = max(0, stock - d) + order                # the order is on the shelf next week
    o = pd.DataFrame(out, columns=["drug", "demand", "sold", "weeks_left"]); g = o.groupby("drug")[["sold", "demand"]].sum()
    return {"target": target, "stockout_weeks_pct": float((o.sold < o.demand - 1e-9).mean() * 100),
            "demand_met_pct": float((g.sold / g.demand).mean() * 100), "avg_leftover_weeks_of_stock": float(o.weeks_left.mean())}


def main():
    w = load(); R = {"weeks": len(w), "from": str(w.index[0].date()), "to": str(w.index[-1].date())}
    b = backtest(w); b["err"] = b.actual - b.pred
    per = b.groupby(["method", "drug"]).apply(lambda g: wape(g.err, g.actual), include_groups=False).unstack() * 100
    R["avg_error_pct"] = per.mean(axis=1).sort_values().to_dict()
    R["error_by_drug"] = per.T.to_dict("index")
    R["best_by_drug"] = per.idxmin().to_dict()
    base, best = "8-week average", per.mean(axis=1).idxmin()
    # Is the winner really better? Resample the 13 forecast rounds.
    e = b.assign(a=b.err.abs()).pivot_table(index="origin", columns=["method", "drug"], values="a", aggfunc="sum")
    act = b[b.method == base].pivot_table(index="origin", columns="drug", values="actual", aggfunc="sum")
    rng = np.random.default_rng(0); diffs = []
    for _ in range(4000):
        i = rng.integers(0, len(act), len(act)); den = act.values[i].sum(0)
        diffs.append(((e[best].values[i].sum(0) - e[base].values[i].sum(0)) / den).mean() * 100)
    R["best_vs_8wk"] = {"best": best, "diff": R["avg_error_pct"][best] - R["avg_error_pct"][base], "ci95": np.percentile(diffs, [2.5, 97.5]).tolist()}
    R["stock"] = {}
    for m in ("8-week average", "ARIMA + yearly cycle"):
        two = two_week_forecasts(w, m); R["stock"][m] = [simulate_stock(w, two, t) for t in (0.80, 0.85, 0.90, 0.95, 0.98)]
    # Stock needed to meet 98.5% of demand, read off each curve.
    R["stock_weeks_for_98.5pct"] = {m: float(np.interp(98.5, [x["demand_met_pct"] for x in v], [x["avg_leftover_weeks_of_stock"] for x in v])) for m, v in R["stock"].items()}
    json.dump(R, open("results.json", "w"), indent=2); print(json.dumps(R, indent=1))

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
    s = per.mean(axis=1).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 4)); simple = {"Last week", "8-week average", "Same weeks last year"}
    ax.barh(s.index, s, color=["#9aa3ad" if k in simple else "#2563a8" for k in s.index])
    for i, v in enumerate(s): ax.text(v + .3, i, f"{v:.0f}%", va="center")
    ax.set(xlabel="Average forecast error (% of sales)", title="Lower is better. Grey = no model needed"); fig.tight_layout(); fig.savefig("figures/methods.png"); plt.close(fig)
    fig, ax = plt.subplots(2, 1, figsize=(7.5, 5), sharex=True)
    for a, c in zip(ax, ("R06", "N05B")): a.plot(w[c], color="#2563a8", lw=1); a.set_title(f"{NAMES[c]}: weekly units sold", loc="left")
    fig.tight_layout(); fig.savefig("figures/sales.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for (m, v), c in zip(R["stock"].items(), ("#9aa3ad", "#2563a8")): ax.plot([x["avg_leftover_weeks_of_stock"] for x in v], [x["demand_met_pct"] for x in v], "o-", color=c, label=m)
    ax.legend(frameon=False); ax.set(xlabel="Stock left on the shelf (weeks of sales)", ylabel="Demand met (%)", title="Up and to the left is better"); fig.tight_layout(); fig.savefig("figures/stock.png"); plt.close(fig)


if __name__ == "__main__":
    main()
