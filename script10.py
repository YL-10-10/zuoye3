import numpy as np
import matplotlib.pyplot as plt


def generate_stock_prices(S0, mu, sigma, T, N, n_stocks=2, seed=42):
    """
    Generate simulated daily price paths for n_stocks.
    Returns: (n_stocks, N+1) array, each row is one stock's price over time.
    """
    np.random.seed(seed)
    dt = T / N
    returns = np.random.normal((mu - 0.5 * sigma**2) * dt,
                               sigma * np.sqrt(dt),
                               size=(n_stocks, N))
    log_returns = np.cumsum(returns, axis=1)
    if np.isscalar(S0):
        S0 = np.full(n_stocks, S0)
    else:
        S0 = np.array(S0)
    prices = S0[:, None] * np.exp(log_returns)
    # 在开头插入初始价格
    prices = np.hstack([S0[:, None], prices])
    return prices


S0 = 100.0
mu = 0.10
sigma = 0.20
T = 1.0
N = 252
n_stocks = 2


prices1 = generate_stock_prices(S0, mu, sigma, T, N, n_stocks=1, seed=42)
prices2 = generate_stock_prices(S0, mu, sigma*1.3, T, N, n_stocks=1, seed=123)


prices = np.vstack([prices1, prices2])
days = np.arange(prices.shape[1])
print("Price array shape:", prices.shape)

plt.figure(figsize=(12, 5))
plt.plot(days, prices[0, :], label='Stock A')
plt.plot(days, prices[1, :], label='Stock B')
plt.xlabel('Trading Day')
plt.ylabel('Price')
plt.title('Simulated Stock Prices')
plt.legend()
plt.grid(True)
plt.show()


log_returns = np.diff(np.log(prices), axis=1)
simple_returns = np.diff(prices, axis=1) / prices[:, :-1]


annual_returns = np.mean(log_returns, axis=1) * 252

annual_vols = np.std(log_returns, axis=1, ddof=1) * np.sqrt(252)

print("\n=== Returns and Volatility ===")
for i in range(n_stocks):
    print(f"Stock {chr(65+i)}: Annual Return {annual_returns[i]:.2%}, Annual Volatility {annual_vols[i]:.2%}")


def sma(data, window):
    """Simple moving average"""
    return np.convolve(data, np.ones(window)/window, mode='valid')

def ema(data, window):
    """Exponential moving average"""
    alpha = 2 / (window + 1)
    ema_vals = np.zeros_like(data)
    ema_vals[0] = data[0]
    for t in range(1, len(data)):
        ema_vals[t] = alpha * data[t] + (1 - alpha) * ema_vals[t-1]
    return ema_vals

window = 20
price_A = prices[0, :]
sma_A = sma(price_A, window)
ema_A = ema(price_A, window)

plt.figure(figsize=(12, 5))
plt.plot(days, price_A, label='Stock A Price')
plt.plot(days[window-1:], sma_A, label=f'{window}-day SMA', linestyle='--')
plt.plot(days, ema_A, label=f'{window}-day EMA', linestyle='-.')
plt.xlabel('Trading Day')
plt.ylabel('Price')
plt.title('Moving Averages')
plt.legend()
plt.grid(True)
plt.show()


weights = np.array([0.5, 0.5])
daily_ret = log_returns.T
cov_matrix = np.cov(daily_ret.T, ddof=1) * 252
corr_matrix = np.corrcoef(daily_ret.T)

print("\n=== Portfolio Risk Analysis ===")
print("Annualized Covariance Matrix:\n", cov_matrix)
print("Correlation Matrix:\n", corr_matrix)

port_annual_return = np.dot(weights, annual_returns)
port_annual_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
print(f"Equal-weighted portfolio: Annual Return {port_annual_return:.2%}, Annual Volatility {port_annual_vol:.2%}")

n_portfolios = 100
weights_range = np.linspace(0, 1, n_portfolios)
returns_list = []
vols_list = []
for w1 in weights_range:
    w2 = 1 - w1
    w = np.array([w1, w2])
    ret = np.dot(w, annual_returns)
    vol = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
    returns_list.append(ret)
    vols_list.append(vol)

returns_list = np.array(returns_list)
vols_list = np.array(vols_list)

plt.figure(figsize=(10, 6))
plt.scatter(vols_list, returns_list, c=weights_range, cmap='viridis', label='Different weight combinations')
plt.scatter(port_annual_vol, port_annual_return, color='red', s=100, label='Equal-weight portfolio')
plt.xlabel('Annual Volatility')
plt.ylabel('Annual Return')
plt.title('Efficient Frontier (Two Stocks)')
plt.colorbar(label='Weight of Stock A')
plt.grid(True)
plt.legend()
plt.show()


window_vol = 30
daily_ret_array = daily_ret
rolling_vol_A = np.array([np.std(daily_ret_array[i-window_vol:i, 0], ddof=1)
                          for i in range(window_vol, len(daily_ret_array)+1)]) * np.sqrt(252)
rolling_vol_B = np.array([np.std(daily_ret_array[i-window_vol:i, 1], ddof=1)
                          for i in range(window_vol, len(daily_ret_array)+1)]) * np.sqrt(252)

plt.figure(figsize=(12, 5))
plt.plot(days[window_vol:], rolling_vol_A, label='Stock A Rolling Volatility')
plt.plot(days[window_vol:], rolling_vol_B, label='Stock B Rolling Volatility')
plt.xlabel('Trading Day')
plt.ylabel('Annualized Volatility')
plt.title(f'{window_vol}-day Rolling Volatility')
plt.legend()
plt.grid(True)
plt.show()