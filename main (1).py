import numpy as np
from scipy import stats

# Dane wejściowe z Zadania 3 (Sales Performance)
n = 10
x_bar = 7
sum_sq_x = 142
s = 4.6098
x_star = 9
alpha = 0.05
df = n - 2

# Oszacowanie punktowe y_hat dla x = 9 lat doświadczenia
y_hat = 80 + 4 * x_star

# Wartość krytyczna z rozkładu t-Studenta dla alpha = 0.05 i df = 8
t_crit = stats.t.ppf(1 - alpha / 2, df)

# a. 95% przedział ufności dla wartości średniej (confidence interval)
se_mean = s * np.sqrt((1 / n) + ((x_star - x_bar) ** 2) / sum_sq_x)
ci_low = y_hat - t_crit * se_mean
ci_high = y_hat + t_crit * se_mean

# b. 95% przedział predykcji dla indywidualnej obserwacji - Tom Smart (prediction interval)
se_pred = s * np.sqrt(1 + (1 / n) + ((x_star - x_bar) ** 2) / sum_sq_x)
pi_low = y_hat - t_crit * se_pred
pi_high = y_hat + t_crit * se_pred

print(f"Oszacowanie punktowe (y_hat): {y_hat:.2f} tys. $")
print(f"Wartość krytyczna t: {t_crit:.4f}\n")

print("--- Podpunkt a: Przedział ufności dla średniej (95%) ---")
print(f"Przedział: ({ci_low:.2f} tys. $, {ci_high:.2f} tys. $)\n")

print("--- Podpunkt b: Przedział predykcji dla Toma Smarta (95%) ---")
print(f"Przedział: ({pi_low:.2f} tys. $, {pi_high:.2f} tys. $)")
