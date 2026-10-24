This is a talk by Max, a co-founder of an open-source time series forecasting startup. The library he links is at "github.com/nyxlab/neural forecast" in the auto-transcript, which is almost certainly **Nixtla**'s `neuralforecast`. The auto-transcript also garbles the model names: "end bits" is **N-BEATS**, "nbtx" is **N-BEATSx**, and "end hits" is **N-HiTS**.

## The big picture

Time series forecasting means predicting future values of something that changes over time, using its own history plus outside information. Examples from the talk include COVID outbreaks by zip code, electricity price and demand, product demand in retail, and readings from millions of factory sensors. Electricity is a good example of why it matters: the grid has to stay balanced at all times, so producing too much or too little has real costs, up to blackouts.

The thread running through the whole talk is a tension between two schools of thought:

- **Classical statistical and econometric models**, such as ARIMA, exponential smoothing and linear regression. These are simple, fast and interpretable, but less flexible.
- **Machine learning and deep learning models**, such as decision trees and neural networks. These can find complex patterns, need less hand-made feature engineering, and can learn from many series at once on GPUs. The downside is that they're harder to understand, so it's hard to trust their forecasts for important decisions.

The team's work tries to bridge the two: neural networks that keep the interpretability of classical methods, and classical methods made fast enough to compete at scale.

## Topic 1: N-BEATSx, an interpretable neural network with outside variables

Economists and central banks have long split a series into understandable parts. The **trend** is the long-term direction. **Seasonality** is the repeating pattern, like daily or yearly cycles. N-BEATS, originally from Element AI, does this split with a neural network. The team added the "x", which stands for **exogenous variables**: outside factors like weather, calendar effects or market data that influence what you're predicting.

The model has three blocks. The trend block fits a smooth polynomial curve. The seasonality block fits a combination of waves (harmonic series). A third block measures how much each outside variable contributes.

**Finding:** tested on electricity price data from five countries' markets, it improved about 20% over the original N-BEATS and beat some models built specifically for electricity prices. You can also see each piece separately: trend, seasonality, and how much the outside variables reduce the leftover error.

## Topic 2: N-HiTS, fast and accurate long-range forecasting

Predicting far into the future, say 1,000 steps ahead, is hard. There are two traditional options:

- **Step-by-step (autoregressive) forecasting** predicts step 1, uses it to predict step 2, and so on. Errors pile up, so accuracy collapses over long horizons.
- **Predicting the whole horizon at once** is more accurate, but the number of parameters grows rapidly with horizon length, making it slow and memory-hungry.

This is the classic bias-variance trade-off. Simple models make systematic errors, while flexible models overfit and cost a lot to run.

N-HiTS takes a different approach. Instead of predicting every single point, each layer looks at the signal at a different "zoom level":

- The first layer predicts only a few widely spaced points, which captures slow, big-picture movement (low frequency).
- Later layers predict more closely spaced points, which captures faster wiggles (higher frequency).
- The model fills in the gaps between points (interpolation) and adds the layers together for the final forecast.

He compares this to the Fourier transform, the mathematical idea that any signal can be built by adding waves of different frequencies.

**Findings:**
- It was about 25% more accurate than state-of-the-art Transformer-based models on electricity, exchange rate and Bay Area traffic data. That includes beating an award-winning AAAI paper from the year before.
- It was about 50 times faster than some Transformer methods, because it uses far fewer parameters.
- Its error stays roughly flat as the horizon grows, while classical models' error shoots up.
- It's interpretable: each layer can be read as one frequency component, with the first acting like a trend.

There's a Google Colab notebook where you can train it on your own data for free. The library also offers automatic hyperparameter selection (AutoML) and a multi-quantile version for **probabilistic forecasting**. That means predicting a range of likely outcomes, not just one number.

## Topic 3: StatsForecast, making classical models fast

The team ported Rob Hyndman's well-known AutoARIMA implementation from R to Python and sped it up with Numba, a tool that compiles Python to fast machine code.

**Findings:**
- It runs about 50 times faster than other ARIMA implementations.
- With Ray, a distributed computing framework, it forecast more than 1 million series in under 30 minutes.
- Seven or eight simple benchmark models were run on 10 million series in under 45 minutes, for under $20 of AWS compute.
- **AutoARIMA vs. Meta's Prophet on 100,000+ series:** AutoARIMA was about 70% more accurate and 37 times faster. In cost terms, that's roughly $10 versus nearly $300 of compute.

This is the talk's most striking finding. Prophet is one of the most popular forecasting libraries, yet a method from the 1960s beat it decisively. Popular doesn't mean best.

## Topic 4: Work in progress

- **Transfer learning / zero-shot forecasting:** pre-train a model on large datasets, then use it on new data it has never seen without retraining. This has worked well for images and language, and if it works for time series, forecasts become very cheap and fast. They had pre-trained hourly, weekly and yearly models in a demo.
- **A forecasting REST API:** you send timestamps and values as JSON and get a forecast back, from any programming language. The aim is to let developers use forecasting without being data scientists.
- **Hierarchical forecasting:** making forecasts add up consistently. If you forecast sales per product, per channel and per country, the product forecasts should sum to the country forecast. Otherwise supply chain planning breaks.
- **A paid end-to-end platform** for deploying forecasting pipelines, which is how the startup plans to make money.

## Key lessons from the talk's closing advice

1. **Be skeptical of blog posts.** Fancy isn't always better.
2. **Always build simple baselines first.** He has seen companies spend months and large sums when a simple ARIMA or Croston model would have done better.
3. **Quick results can mislead.** Do the actual validation work.
4. **Simpler models are often better** (Occam's razor).
5. His blunt corollary: Prophet is not suited to forecasting time series at scale.

## Insights from the Q&A

- **Do neural networks need lots of data?** Generally yes, more data helps. But there's no silver bullet, so test which model works best on your data.
- **Sudden changes in behavior (regime changes, like pre- and post-COVID):** some deep learning models can pick these up automatically. You can also help classical models with indicator variables, such as a "post-COVID" flag. Forecasting is part science, part art, and human domain knowledge still matters.
- **How are the blocks connected?** They're layers stacked in sequence inside one model, not separate models combined as an ensemble.
- **Missing data:** a very practical point. In retail, "missing" often actually means zero sales that were never recorded. Filling these gaps with guessed values causes serious errors, so always check what missing means. For sparse or noisy data, a simple model like Croston often works best.
- **Hyperparameter tuning:** the library ships predefined search spaces that work well across many datasets, plus configurable cross-validation windows.
- **Multiple related series (multivariate models):** these are possible, and a multivariate N-HiTS was in development. But univariate N-HiTS and N-BEATS often beat multivariate models, so try simple univariate approaches first.

## The one-sentence takeaway

Deep learning can now beat older methods on accuracy, speed and interpretability for hard problems like long-range forecasting, but classical models remain extremely strong, so always benchmark against simple baselines before reaching for anything fancy.