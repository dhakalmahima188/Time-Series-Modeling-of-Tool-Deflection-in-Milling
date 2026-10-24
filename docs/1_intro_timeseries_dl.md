Deep learning for time series is about learning a function that maps a window of past observations (plus any extra context) to something you care about: future values, a label, an anomaly score, or a filled-in gap. The core ideas are simple, but time series data has quirks that make naive application of deep learning surprisingly easy to get wrong. Below is a fairly complete tour, from the nature of the data through architectures, training, evaluation, and practical advice.

## What makes time series different

Time series data has three properties that shape every modeling decision.

First, **order matters**. Observations are not independent; today's value is correlated with yesterday's (autocorrelation), and patterns often repeat at fixed intervals (seasonality: daily, weekly, yearly). A model must be able to exploit these dependencies across time, sometimes over very long ranges.

Second, **the data is often non-stationary**. The mean, variance, and even the structure of a series can drift over time because of trends, regime changes, or external shocks (a pandemic, a product launch, a price change). A model trained on one regime can fail quietly on the next. This is the main reason normalization strategies matter so much in time series deep learning.

Third, **the future is unknown at prediction time**, which sounds obvious but creates a whole class of bugs. Any feature, scaling statistic, or validation split that lets information from the future leak into training will produce excellent offline metrics and poor real-world performance.

Additional complications include multiple series that may or may not influence each other (multivariate data), irregular sampling or missing values, multiple time scales mixed in one signal, and noisy, heavy-tailed, or intermittent values (e.g., retail demand that is zero most days).

## The main tasks

**Forecasting** is the most common task: given the past L steps (the lookback window), predict the next H steps (the horizon). Forecasts can be *point* forecasts (a single number per step) or *probabilistic* (a distribution or set of quantiles per step), and the latter is usually more useful for decisions like inventory or capacity planning.

**Classification** assigns a label to an entire sequence, such as recognizing an activity from accelerometer data or a heart condition from an ECG.

**Anomaly detection** flags points or segments that deviate from normal behavior, often by training a model to forecast or reconstruct normal data and treating large errors as anomalies.

**Imputation** fills in missing values, and **representation learning** learns general-purpose embeddings of series (often self-supervised) for use in downstream tasks.

An important distinction in forecasting is **local vs. global models**. Classical methods like ARIMA fit one model per series. Deep learning shines when you train a single *global* model across thousands or millions of related series (all products in a store, all sensors in a factory), letting it learn shared patterns and transfer knowledge to series with little history.

## Preparing the data

Almost every deep time series model consumes data as **sliding windows**. You cut the series into (input, target) pairs, where the input is L consecutive steps and the target is the following H steps, then slide forward and repeat. The choice of L is a real hyperparameter: too short and the model cannot see seasonal cycles, too long and it overfits or slows down.

**Normalization** is critical. Because series can have wildly different scales (one product sells 5 units a day, another 50,000), models usually normalize per series, often per window. A popular technique called RevIN (reversible instance normalization) subtracts each input window's mean and divides by its standard deviation before the model, then reverses the transformation on the output. This simple trick handles a lot of distribution shift and is used in many modern architectures.

**Covariates** come in three flavors, and keeping them straight prevents leakage. *Static* covariates never change (store location, product category). *Known future* covariates are available ahead of time (calendar features, holidays, planned promotions). <span style="color:red">
*Past-observed* covariates are only known up to the present (weather readings, competitor prices), so they can only be used in the lookback window.
</span>


**Splitting** must respect time. Never shuffle randomly across time for validation; instead train on earlier data and validate on later data. The gold standard is *rolling-origin* or *walk-forward* backtesting, where you repeatedly move the cutoff point forward and evaluate on the window just after it, mimicking how the model will actually be used.

## The architecture families

### Recurrent neural networks (RNNs, LSTMs, GRUs)

RNNs process a sequence one step at a time, maintaining a hidden state that summarizes everything seen so far. Plain RNNs struggle with long dependencies because gradients vanish or explode as they're propagated back through many steps. LSTMs and GRUs fix this with gating mechanisms: learned "gates" decide what to keep in memory, what to forget, and what to output, which lets information flow across hundreds of steps.

<span style="color:red">
For forecasting, RNNs are often used in an *encoder-decoder (seq2seq)* setup: the encoder reads the history into a state, and the decoder unrolls that state into the forecast. A landmark model here is **DeepAR** (Amazon), a global autoregressive LSTM that outputs the parameters of a probability distribution at each step (Gaussian for continuous data, negative binomial for counts) and is trained by maximum likelihood. Sampling from it produces probabilistic forecasts.
</span>



RNNs are intuitive and handle variable-length input well, but they're sequential (hard to parallelize on GPUs) and have largely been overtaken on benchmarks by the families below.

### Convolutional networks (CNNs, TCNs)

1D convolutions slide learned filters along the time axis, detecting local patterns like spikes, ramps, or short cycles. For forecasting, two modifications are key. **Causal convolutions** only look at past and present inputs, never future ones. **Dilated convolutions** skip inputs with increasing gaps at each layer (1, 2, 4, 8, ...), so the receptive field grows exponentially with depth: ten layers can see over a thousand steps back.

This idea came from **WaveNet** (originally for audio) and was generalized into the **Temporal Convolutional Network (TCN)**, which often matches or beats LSTMs while training much faster because convolutions parallelize well. CNNs are also very strong for classification; InceptionTime and ResNet-style 1D networks are standard baselines there. A more recent twist, **TimesNet**, reshapes a 1D series into a 2D grid based on detected periods (e.g., days × hours) so 2D convolutions can capture both intra-period and inter-period patterns.

### MLP-based models

It surprised many people that simple stacks of fully connected layers can be state-of-the-art forecasters. **N-BEATS** uses deep stacks of MLP blocks with residual connections, where each block produces a partial forecast and a "backcast" that is subtracted from the input, so later blocks model what earlier ones missed. It can be configured to decompose forecasts into interpretable trend and seasonality components. **N-HiTS** extends this with multi-rate sampling, so different blocks specialize in different frequencies, which helps on long horizons.

In 2023, a paper titled "Are Transformers Effective for Time Series Forecasting?" showed that **DLinear**, essentially a single linear layer applied after splitting the series into trend and remainder, beat several elaborate Transformer models on standard long-horizon benchmarks. That was a healthy wake-up call: always include simple baselines. Later MLP models like **TiDE** and **TSMixer** build on this and add covariate handling and cross-channel mixing.

### Transformers

Transformers use self-attention, letting every time step directly attend to every other step, which in principle captures long-range dependencies without the step-by-step bottleneck of RNNs. Two problems arise. Attention cost grows quadratically with sequence length, and individual time steps carry very little meaning on their own (unlike words), so attention over raw points is noisy.

Early efforts focused on efficiency: **Informer** used sparse attention, **Autoformer** built in series decomposition and replaced attention with an auto-correlation mechanism, and **FEDformer** worked in the frequency domain. The more durable breakthroughs changed what a token *is*:

**PatchTST** splits each series into patches (e.g., chunks of 16 steps) and treats each patch as a token, much like Vision Transformers treat image patches. This shortens the sequence dramatically and gives each token meaningful local content. It also uses *channel independence*: each variable in a multivariate series is processed separately with shared weights, which turned out to be more robust than mixing channels naively.

**iTransformer** flips the axes: each entire variable's history becomes one token, and attention runs across variables rather than across time, explicitly modeling relationships between series.

The **Temporal Fusion Transformer (TFT)** takes a different, more practical angle. It combines LSTM layers for local processing, attention for long-range patterns, and variable selection networks that learn which covariates matter. It outputs quantile forecasts and offers interpretability (you can inspect attention weights and variable importances), which makes it popular in business settings.

### State space models

Structured state space models such as **S4** and **Mamba** model sequences through learned linear dynamical systems, combining the long memory of recurrence with parallelizable training and linear scaling in sequence length. They're promising for very long sequences, like high-frequency sensor data, and are an active research area.

### Graph neural networks

When series have a known spatial or relational structure (traffic sensors on a road network, power grid nodes, stores in a supply chain), **spatio-temporal graph networks** like DCRNN and Graph WaveNet combine temporal layers with graph convolutions so each node's forecast is informed by its neighbors.

### Foundation models

The newest development is large pretrained models trained on huge, diverse collections of time series that can forecast *zero-shot* on data they've never seen. **Chronos** (Amazon) scales and quantizes values into a vocabulary of tokens and trains a language-model architecture on them. **TimesFM** (Google) is a decoder-only model operating on patches. **Moirai** (Salesforce), **Lag-Llama**, **MOMENT**, and **TimeGPT** (Nixtla) follow related ideas. These are very useful as strong out-of-the-box baselines, for cold-start problems, or when you lack the data to train your own model, and many can be fine-tuned on your domain.

### Quick comparison

| Family | Key strength | Main weakness | Representative models |
|---|---|---|---|
| RNN / LSTM | Natural sequential modeling, probabilistic autoregression | Slow, struggles with very long contexts | DeepAR, seq2seq LSTM |
| CNN / TCN | Fast, large receptive fields, great for classification | Fixed receptive field | WaveNet, TCN, TimesNet, InceptionTime |
| MLP | Simple, fast, surprisingly strong | Less flexible with complex covariates (varies) | N-BEATS, N-HiTS, DLinear, TiDE |
| Transformer | Long-range patterns, rich covariate handling | Data-hungry, can overfit, costly | PatchTST, iTransformer, TFT |
| State space | Linear scaling to very long sequences | Newer, less tooling | S4, Mamba |
| Graph NN | Explicit cross-series structure | Requires a meaningful graph | DCRNN, Graph WaveNet |
| Foundation | Zero-shot, little data required | Generic, may miss domain specifics | Chronos, TimesFM, Moirai |

## Training considerations

**Multi-step strategy.** A *recursive* (autoregressive) model predicts one step, feeds that prediction back in, and repeats. This is flexible but errors compound over the horizon. A *direct* (multi-output) model predicts all H steps at once from the same input, avoiding error accumulation; most modern long-horizon models work this way. Autoregressive models trained with *teacher forcing* (feeding ground truth during training) can suffer from *exposure bias*, since at inference they see their own imperfect predictions instead.

**Loss functions.** MSE penalizes large errors heavily and targets the mean; MAE is more robust and targets the median. For probabilistic forecasting, you either output distribution parameters and minimize negative log-likelihood, or output several quantiles and minimize the *quantile (pinball) loss*, which asymmetrically penalizes over- and under-prediction. Quantile outputs are distribution-free and easy to use for decisions like "stock enough to cover the 90th percentile of demand." *Conformal prediction* can be layered on top of any model to produce prediction intervals with statistical coverage guarantees.

**Channel independence vs. dependence.** For multivariate data, you can model each variable separately with shared weights (robust, less overfitting) or let the model mix information across variables (can capture real interactions, but more prone to fitting spurious correlations). Channel independence is often the safer default unless you know the series genuinely drive each other.

**Regularization.** Time series datasets are frequently smaller than they look (a million rows of one sensor is still one series), so dropout, weight decay, early stopping on a temporal validation set, and data augmentation (jittering, scaling, window slicing, mixing series) all help.

## Evaluation done properly

Always compare against **simple baselines**: the naive forecast (repeat the last value), the seasonal naive forecast (repeat last week's or last year's value), exponential smoothing (ETS), ARIMA, and a gradient boosted tree model like LightGBM on lag features. In many practical forecasting competitions, notably M5 (Walmart sales), gradient boosting with good feature engineering beat pure deep learning, so a deep model must earn its complexity.

For metrics, scale-dependent ones like MAE and RMSE can't be compared across series of different magnitudes. Scale-free alternatives include MAPE (problematic near zero), sMAPE, and **MASE**, which divides your error by the error of a naive seasonal forecast; a MASE below 1 means you beat the naive method. For probabilistic forecasts, use CRPS (continuous ranked probability score) or weighted quantile loss, and check calibration: do your 90% intervals actually contain the truth about 90% of the time?

Evaluate with rolling-origin backtests across several cutoffs rather than one split, since a single test window can be unrepresentative (a holiday season, an outage).

## When deep learning is (and isn't) the right tool

Deep learning tends to win when you have **many related series** to train a global model, **long or complex histories**, **rich covariates** with nonlinear interactions, **high-frequency or high-dimensional** data (sensors, audio, physiological signals), or tasks like classification and anomaly detection on raw signals where feature engineering is hard.

Classical statistical methods or gradient boosting often win when you have **a few short series**, strong and simple seasonality, a need for transparent and auditable models, or limited compute and engineering budget. A sensible modern workflow is to start with naive baselines, add a statistical model and a boosted tree model, try a pretrained foundation model zero-shot, and only then invest in training a custom deep architecture if the gap justifies it.

## Tooling

The Python ecosystem is mature. **NeuralForecast** (Nixtla) provides fast implementations of N-BEATS, N-HiTS, PatchTST, TFT, and more, alongside its sibling StatsForecast for classical baselines. **Darts** offers a unified API across statistical, tree-based, and deep models with built-in backtesting. **GluonTS** focuses on probabilistic models like DeepAR, and **PyTorch Forecasting** is a solid choice for TFT and DeepAR in PyTorch. **sktime** and **tsai** cover classification and broader tasks. Most foundation models (Chronos, TimesFM, Moirai) are available on Hugging Face and can be run in a few lines.

If you tell me what kind of data and task you're working with (forecast horizon, number of series, frequency, covariates), I can suggest a concrete model shortlist and evaluation setup.

# 2 - ARIMA
ARIMA (AutoRegressive Integrated Moving Average) is the classic statistical model for forecasting a single time series. Where deep learning learns patterns from huge amounts of data with millions of parameters, ARIMA explains a series using a handful of parameters built on one idea: **the next value is a linear combination of recent past values and recent past forecast errors**. It's simple, interpretable, and still a standard baseline that deep models have to beat.

## The three building blocks

The name describes its three components, each controlled by one number in the notation **ARIMA(p, d, q)**.

### AR (AutoRegressive), order p

The autoregressive part says the current value depends on its own previous p values:

$$y_t = c + \phi_1 y_{t-1} + \phi_2 y_{t-2} + \dots + \phi_p y_{t-p} + \varepsilon_t$$

Here the φ coefficients measure how strongly each lag influences the present, c is a constant, and ε_t is random noise (white noise: zero mean, constant variance, uncorrelated over time). An AR(1) model with φ = 0.8 means "today is 80% of yesterday plus a constant plus noise," which produces a series that wanders but is pulled back toward a long-run mean. For an AR model to be stable (stationary), the coefficients must satisfy certain conditions; for AR(1), that's simply |φ| < 1.

### I (Integrated), order d

AR and MA models assume the series is **stationary**: its mean and variance don't change over time. Real data often has trends, so ARIMA handles this by **differencing**: instead of modeling the values, it models the changes between consecutive values.

$$y'_t = y_t - y_{t-1}$$

If one round of differencing removes the trend, d = 1. If the trend itself is changing (e.g., a quadratic curve), you may need d = 2, which differences the differences. "Integrated" refers to the reverse step: after forecasting the differences, you add them back up (integrate) to get forecasts on the original scale. In practice, d is almost always 0, 1, or 2.

### MA (Moving Average), order q

The moving average part says the current value depends on the previous q forecast errors (shocks):

$$y_t = c + \varepsilon_t + \theta_1 \varepsilon_{t-1} + \theta_2 \varepsilon_{t-2} + \dots + \theta_q \varepsilon_{t-q}$$

This captures short-lived effects of surprises. If last week's sales were unexpectedly high due to a one-off event, an MA term lets part of that surprise carry into this week's prediction, then fade away after q steps. (Despite the name, this is unrelated to the "moving average" used for smoothing charts.)

## The full model and its representation

Putting the pieces together: difference the series d times to get a stationary series y′, then model y′ with p AR terms and q MA terms:

$$y'_t = c + \sum_{i=1}^{p} \phi_i \, y'_{t-i} + \sum_{j=1}^{q} \theta_j \, \varepsilon_{t-j} + \varepsilon_t$$

Statisticians usually write this compactly using the **backshift operator** B, where B·y_t = y_{t−1} (it shifts a value one step back in time). Then (1 − B) is first differencing, and the whole model becomes:

$$\underbrace{(1 - \phi_1 B - \dots - \phi_p B^p)}_{\text{AR part}} \; \underbrace{(1 - B)^d}_{\text{differencing}} \; y_t = c + \underbrace{(1 + \theta_1 B + \dots + \theta_q B^q)}_{\text{MA part}} \; \varepsilon_t$$

This notation shows the "architecture" clearly: the left side transforms the observed series (differencing, then removing its own autoregressive structure), and the right side says what remains is a weighted combination of random shocks. Some familiar special cases fall out naturally. ARIMA(0,1,0) is a random walk, where each value is the previous one plus noise. ARIMA(0,1,1) is equivalent to simple exponential smoothing. ARIMA(p,0,0) is a pure AR(p) model, and ARIMA(0,0,q) is a pure MA(q) model.

## Seasonal and extended variants

**SARIMA** adds a seasonal layer, written ARIMA(p,d,q)(P,D,Q)ₘ, where m is the season length (12 for monthly data with yearly seasonality, 7 for daily data with weekly seasonality). P, D, and Q work like p, d, q but at seasonal lags: a seasonal AR term relates this January to last January, and seasonal differencing subtracts the value from one season ago (y_t − y_{t−12}). The classic "airline model," ARIMA(0,1,1)(0,1,1)₁₂, is a famous example for monthly data with trend and seasonality.

**ARIMAX** (or regression with ARIMA errors) adds external variables, such as price, promotions, temperature, or holidays, as regressors, with the ARIMA structure modeling whatever correlation remains in the residuals.

## How you build an ARIMA model: the Box-Jenkins method

Fitting ARIMA follows a well-established cycle.

**1. Make the series stationary (choose d).** Plot the series and look for trends or changing variance. A log transform often stabilizes variance that grows with the level. Then difference until the series looks stable around a constant mean. The **ADF** (Augmented Dickey-Fuller) and **KPSS** tests give a formal check: ADF tests the null hypothesis that the series is non-stationary, KPSS tests the opposite.

**2. Identify p and q.** Two plots guide this. The **ACF** (autocorrelation function) shows the correlation between the series and its lagged self at each lag. The **PACF** (partial autocorrelation function) shows the correlation at each lag after removing the effects of shorter lags. Their characteristic shapes hint at the model order:

| Pattern | ACF | PACF | Suggests |
|---|---|---|---|
| Pure AR(p) | Decays gradually | Cuts off sharply after lag p | p = cutoff lag, q = 0 |
| Pure MA(q) | Cuts off sharply after lag q | Decays gradually | q = cutoff lag, p = 0 |
| Mixed ARMA | Decays gradually | Decays gradually | Try small p and q, compare by AIC |

**3. Estimate the parameters.** The φ and θ coefficients are estimated by maximum likelihood. Software handles this.

**4. Compare candidate models.** Fit several plausible orders and pick the one with the lowest **AIC** or **BIC**, which reward goodness of fit while penalizing extra parameters. Tools like `auto_arima` (pmdarima) or `AutoARIMA` (StatsForecast) automate this search.

**5. Check the residuals.** If the model has captured the structure, the residuals should look like white noise: no remaining autocorrelation (check with an ACF plot and the **Ljung-Box test**), roughly constant variance, and ideally near-normal. Leftover patterns mean the model is missing something, so you revise and repeat.

**6. Forecast and validate.** Evaluate on a held-out later period, ideally with rolling-origin backtesting, against naive baselines.

## A worked example by hand

Suppose a small company's monthly revenue (in thousands) over five months is:

**100, 104, 110, 113, 119**

There's a clear upward trend, so the series isn't stationary. Differencing once (d = 1) gives the month-to-month changes:

**4, 6, 3, 6**

These hover around a stable level, so the differenced series looks stationary. Suppose analysis suggests an AR(1) model on the differences, giving ARIMA(1,1,0), and fitting produces c = 2.5 and φ = 0.4. The model on the differenced scale is:

$$y'_t = 2.5 + 0.4 \, y'_{t-1} + \varepsilon_t$$

**Forecasting month 6.** The last observed change is 6, so the predicted change is 2.5 + 0.4 × 6 = 4.9. Integrating back to the original scale: 119 + 4.9 = **123.9**.

**Forecasting month 7.** We don't know the real month-6 change yet, so we use the predicted one (this is recursive forecasting). The predicted change is 2.5 + 0.4 × 4.9 = 4.46, giving 123.9 + 4.46 = **128.36**.

If you keep going, the predicted change converges to c / (1 − φ) = 2.5 / 0.6 ≈ 4.17 per month. That reveals what this model "believes": revenue grows by about 4.17k per month in the long run, with short-term deviations that fade at a rate set by φ. Prediction intervals also widen with each step, because uncertainty accumulates over the horizon.

(Five data points is far too few to fit a real model; the example only shows the mechanics. In practice you'd want at least 50 observations, and several full seasonal cycles for SARIMA.)

## A minimal code example

In Python with statsmodels, fitting and forecasting looks like this:

```python
from statsmodels.tsa.arima.model import ARIMA

model = ARIMA(series, order=(1, 1, 0))           # or seasonal_order=(P, D, Q, m)
fit = model.fit()
print(fit.summary())                               # coefficients, AIC, diagnostics
forecast = fit.get_forecast(steps=12)
print(forecast.predicted_mean, forecast.conf_int())
```

## Typical use cases

ARIMA works well for **single, reasonably regular series with a moderate amount of history**, including:

- **Business and sales forecasting:** monthly revenue, product demand, inventory and staffing plans, especially at aggregated levels where series are smooth.
- **Economics and finance:** GDP, inflation, unemployment, interest rates. ARIMA has long been a workhorse in econometrics (though it's not useful for predicting stock prices, which behave close to a random walk).
- **Energy and utilities:** short-term electricity or gas load forecasting, often as SARIMA with weather covariates.
- **Operations and IT:** web traffic, call center volume, server load, and cloud cost or capacity trends.
- **Anomaly detection:** forecast the expected value and flag observations that fall outside the prediction interval.
- **Baselines:** even when you plan to use deep learning, ARIMA is a fast, honest benchmark.

## Strengths and limitations

ARIMA's strengths are **interpretability** (each coefficient has a clear meaning), **statistical rigor** (built-in prediction intervals and diagnostic tests), **small data requirements**, and **speed**. On short, clean series it is often as accurate as far more complex models.

Its limitations explain why deep learning methods emerged. ARIMA is **linear**, so it can't capture nonlinear effects or interactions. It's **univariate and local**: you fit one model per series, so it can't learn shared patterns across thousands of related series the way a global deep model can. It handles **only one seasonal period** (SARIMA), which struggles with data that has daily, weekly, and yearly cycles at once (TBATS, Prophet, or deep models handle this better). Long-horizon forecasts **revert to the mean or the trend** and lose detail. It also requires manual or automated **order selection** and assumes the underlying structure stays stable, so regime changes break it.

A useful mental bridge to the deep learning models discussed earlier: ARIMA is essentially a tiny, linear, hand-specified sequence model. An AR(p) model is mathematically a single linear layer applied to a lookback window of length p, which is part of why the linear DLinear model performed so well on benchmarks. Deep learning generalizes this same idea with nonlinear layers, much longer contexts, covariates, and training across many series at once.
