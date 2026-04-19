import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.optimize import differential_evolution, dual_annealing, basinhopping, minimize

# 1.          
def target_func(x, m=1.0):
    return 1 / (1 + m * np.exp(-x))

def nested_sine_model(x, params):
    # params: [b, c, scale, offset, a0, a1, ...]
    b, c, scale, offset = params[0:4]
    nest_params = params[4:]
    val = b * x - c
    for a in nest_params:
        val = a * np.sin(val)
    return scale * val + offset

def objective(params, x_data, y_true):
    y_pred = nested_sine_model(x_data, params)
    return np.max(np.abs(y_true - y_pred))

# 2.              
def run_comparison(m=1.0, depth=2):
    x_data = np.linspace(-6 + np.log(m), 6 + np.log(m), 400)
    y_true = target_func(x_data, m)
    
    #        [b, c, scale, offset, a0, a1...]
    bounds = [(0.1, 2), (-10, 10), (0.4, 0.6), (0.4, 0.6)] + [(-2, 2)] * (depth + 1)
    initial_guess = [1, 0, 0.5, 0.5] + [1] * (depth + 1)

    results = {}

    # --- A. Differential Evolution ---
    start = time.time()
    res_de = differential_evolution(objective, bounds, args=(x_data, y_true), tol=1e-4)
    results['Diff Evolution'] = (res_de.fun, res_de.x, time.time() - start)

    # --- B. Dual Annealing ---
    start = time.time()
    res_da = dual_annealing(objective, bounds, args=(x_data, y_true))
    results['Dual Annealing'] = (res_da.fun, res_da.x, time.time() - start)

    # --- C. Basinhopping ---
    start = time.time()
    # BH      minimize_kwargs
    res_bh = basinhopping(objective, initial_guess, 
                          minimizer_kwargs={"args": (x_data, y_true), "bounds": bounds},
                          niter=50)
    results['Basinhopping'] = (res_bh.fun, res_bh.x, time.time() - start)

    # --- D. L-BFGS-B (Local Only) ---
    start = time.time()
    res_local = minimize(objective, initial_guess, args=(x_data, y_true), 
                         method='L-BFGS-B', bounds=bounds)
    results['L-BFGS-B (Local)'] = (res_local.fun, res_local.x, time.time() - start)

    # 3.      
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    ax1.plot(x_data, y_true, 'k--', lw=3, label='Target', alpha=0.5)
    
    print(f"{'Algorithm':<20} | {'Max Error':<12} | {'Time (s)':<8}")
    print("-" * 45)
    
    for name, (err, params, t) in results.items():
        y_pred = nested_sine_model(x_data, params)
        ax1.plot(x_data, y_pred, label=f'{name}')
        ax2.bar(name, err)
        print(f"{name:<20} | {err:<12.6f} | {t:<8.2f}")

    ax1.set_title(f"Approximation Comparison (m={m})")
    ax1.legend()
    ax1.grid(True)
    ax2.set_title("Max Error Comparison (Lower is better)")
    ax2.set_ylabel("Max Absolute Error")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

#     


print("depth=2")
run_comparison(m=5.0, depth=2)

print("depth=3")
run_comparison(m=5.0, depth=3)

print("depth=4")
run_comparison(m=5.0, depth=4)

print("depth=5")
run_comparison(m=5.0, depth=5)

print("depth=6")
run_comparison(m=5.0, depth=6)