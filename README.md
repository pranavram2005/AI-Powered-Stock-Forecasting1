# Stock Forecasting Lab

Upload a price history CSV, pick a model architecture, and see how well it predicts the next stretch of prices — with the chart and the error numbers side by side.

This started as a question I couldn't find a straight answer to: **does stacking more exotic layers onto an LSTM actually help on stock data, or does everybody just assume it does?** So instead of building one model, this builds eight and runs them on the same NIFTY series so they can be compared fairly.

## The models

Pick one from the dropdown and it gets built, trained and scored:

| Option | Architecture |
|---|---|
| `LSTM` | 4 stacked LSTM layers with dropout, then Conv1D + pooling |
| `CNN_ONLY` | Convolutional layers only |
| `GRU_ONLY` | Two GRU layers |
| `LSTM-Stacked_CNN` | Stacked LSTM feeding deeper convolutional blocks |
| `LSTM-CNN` | LSTM into a single CNN block |
| `LSTM-GRU` | Stacked GRU variant |
| `LSTM-Transformer` | `MultiHeadAttention` + `LayerNormalization` |
| `LSTM-SVR` | A deep model, then an SVR fitted to its **residuals** |

The `LSTM-SVR` one is the idea I liked most. Rather than hoping a bigger network fixes a systematic bias, it lets the neural net predict, measures where it was consistently wrong, and trains a separate support vector regressor on that error pattern. Then it adds the correction back. A small model cleaning up after a big one.

## What else it reports

Beyond the forecast, each run also produces:

- **Trend** — a 30-day rolling mean
- **Seasonality** — `seasonal_decompose` splitting the series into trend, seasonal and residual parts
- **Anomalies** — `IsolationForest` flagging unusual trading days
- **Error metrics** — RMSE, MAE and R², so you can argue with the chart

Charts are rendered with Matplotlib, encoded to base64 and dropped straight into the page — no static file juggling.

## How it works

```
   your CSV
      |
   preprocess + MinMaxScaler (0-1)
      |
   90-day sliding windows -> train / validation split
      |
   chosen architecture trains
      |
   predict -> inverse-transform back to rupees
      |
   chart + RMSE / MAE / R2 + trend, seasonality, anomalies
```

Prices get scaled to 0–1 before training because neural nets handle small bounded numbers far better than raw values in the thousands, then predictions are inverse-transformed back to real prices for the chart.

## Tech

Django · TensorFlow/Keras · scikit-learn · statsmodels · pandas · NumPy · Matplotlib

## Running it

```bash
pip install django tensorflow scikit-learn statsmodels pandas numpy matplotlib
cd NIFTY_Project
python manage.py runserver
```

Open `http://127.0.0.1:8000`, upload a CSV with a `Close` column, choose a model, submit.

## Honest limitations

Worth reading before you trust any number this produces.

- **Training is set to `epochs=1`.** That's there to keep the web request from timing out, but one epoch is nowhere near convergence. The numbers you get from the UI are a smoke test, not a real benchmark. Raise the epochs and train offline if you want results you can quote.
- **There's a bug in the model selector.** The architecture checks are a chain of separate `if` statements ending in an `else`, so for most selections the chosen model gets overwritten by the default LSTM right after it's built. Only `LSTM-Transformer` reliably survives. Converting the chain to `if / elif / else` fixes it — I'm leaving the note here rather than quietly patching it, because anyone comparing architectures needs to know.
- **Stock prices are close to a random walk.** Low error on next-day prediction mostly means the model learned to repeat yesterday's price. It does not mean you can trade on this.
- Training happens inside the HTTP request, so the page hangs while the model fits. A real version would queue this.
- This is a learning project. Not financial advice, and not something to put money behind.
