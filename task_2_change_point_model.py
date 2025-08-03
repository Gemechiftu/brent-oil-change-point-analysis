import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pymc3 as pm
import arviz as az

# Load your data
df = pd.read_csv("brent_oil_prices.csv")  # replace with your actual file

# Parse dates and sort
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')

# Set Date as index
df.set_index('Date', inplace=True)

# Plot the raw price
df['Price'].plot(figsize=(12, 6), title="Brent Oil Price Over Time")
plt.ylabel("Price")
plt.grid()
plt.show()
# Calculate log returns
df['log_return'] = np.log(df['Price'] / df['Price'].shift(1))
df = df.dropna()

# Plot log returns
df['log_return'].plot(figsize=(12, 6), title="Log Returns of Brent Oil Price")
plt.grid()
plt.show()
log_returns = df['log_return'].values
n = len(log_returns)

with pm.Model() as model:
    # 1. Prior for the change point
    tau = pm.DiscreteUniform('tau', lower=0, upper=n - 1)
    
    # 2. Priors for mean and standard deviation before and after
    mu1 = pm.Normal('mu1', mu=0, sigma=1)
    mu2 = pm.Normal('mu2', mu=0, sigma=1)
    sigma = pm.HalfNormal('sigma', sigma=1)

    # 3. Define the switching mean
    mu = pm.math.switch(tau >= np.arange(n), mu1, mu2)

    # 4. Likelihood
    obs = pm.Normal('obs', mu=mu, sigma=sigma, observed=log_returns)

    # 5. Sampling
    trace = pm.sample(2000, tune=1000, return_inferencedata=True, random_seed=42)
# Summary statistics
az.summary(trace, var_names=['mu1', 'mu2', 'tau'])

# Trace plots
az.plot_trace(trace, var_names=['mu1', 'mu2', 'tau'])
plt.show()
# Plot the posterior distribution of tau
az.plot_posterior(trace, var_names=["tau"])
plt.title("Posterior distribution of Change Point (τ)")
plt.show()

# Get the most likely change point index and date
tau_mean = int(trace.posterior['tau'].mean())
change_date = df.index[tau_mean]
print("Estimated change point date:", change_date)
# Plot the mean before and after
az.plot_posterior(trace, var_names=['mu1', 'mu2'])
plt.title("Posterior Distributions of Mean Log Return Before and After Change")
plt.show()

mu1_mean = trace.posterior['mu1'].mean().values
mu2_mean = trace.posterior['mu2'].mean().values
impact = ((mu2_mean - mu1_mean) / abs(mu1_mean)) * 100

print(f"Mean before: {mu1_mean:.5f}")
print(f"Mean after: {mu2_mean:.5f}")
print(f"Relative change in mean: {impact:.2f}%")

