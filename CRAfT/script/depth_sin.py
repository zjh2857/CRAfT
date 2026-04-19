import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
import time

def target_func(x, m):
    return 1 / (1 + m * np.exp(-x))

def pure_nested_sine(x, params):
    # b, c, scale, offset, a0...an
    b, c, scale, offset = params[0:4]
    val = b * x - c
    for a in params[4:]:
        val = a * np.sin(val)
    return scale * val + offset

def objective(params, x_data, y_true):
    y_pred = pure_nested_sine(x_data, params)
    return np.max(np.abs(y_true - y_pred))

def run_visual_experiment(m=1.0, x_half_range=30):
    center = np.log(m)
    x_data = np.linspace(center - x_half_range, center + x_half_range, 2500)
    y_true = target_func(x_data, m)

    depths = [2, 3, 4, 5, 6]
    results = []

    print(f"        (Range: ±{x_half_range}, m={m})...")
    
    for d in depths:
        #       
        #         b(  )       a(    )    1      
        bounds = [(0.001, 0.15), (-2, 2), (0.45, 0.55), (0.45, 0.55)] + [(0.8, 1.8)] * (d + 1)
        
        start = time.time()
        res = differential_evolution(
            objective, bounds, args=(x_data, y_true),
            popsize=15, strategy='best1bin', mutation=(0.5, 1), tol=1e-6, maxiter=800
        )
        print(res.x)
        y_pred = pure_nested_sine(x_data, res.x)
        error = np.abs(y_true - y_pred)
        results.append({'depth': d, 'y_pred': y_pred, 'error': error, 'max_err': res.fun})
        print(f"Depth {d:2}     |     : {res.fun:.6f} |   : {time.time()-start:.1f}s")

    # ---      ---
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 18), gridspec_kw={'height_ratios': [1.5, 1, 1]})

    colors = plt.cm.plasma(np.linspace(0, 0.8, len(depths)))

    #  1            
    ax1.plot(x_data, y_true, 'k--', lw=4, alpha=0.3, label='Target (Sigmoid)')
    for i, res in enumerate(results):
        ax1.plot(x_data, res['y_pred'], color=colors[i], lw=2, label=f'Depth {res["depth"]}')
    ax1.set_title(f"Approximation over Wide Range (±{x_half_range})", fontsize=15)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    #  2            
    #                   “  ”
    for i, res in enumerate(results):
        ax2.plot(x_data, res['error'], color=colors[i], lw=1.5, label=f'Depth {res["depth"]}')
    ax2.set_title("Absolute Error (Linear Scale - Notice the 'Ears' at boundaries)", fontsize=14)
    ax2.set_ylabel("Absolute Error")
    ax2.set_ylim(0, 0.1) #          
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    #  3       Log Scale 
    #              “   ”  
    for i, res in enumerate(results):
        ax3.semilogy(x_data, res['error'] + 1e-10, color=colors[i], lw=1.5, label=f'Depth {res["depth"]}')
    ax3.set_title("Logarithmic Error (Sensitivity Analysis)", fontsize=14)
    ax3.set_ylabel("Error (Log10)")
    ax3.set_xlabel("x")
    ax3.legend()
    ax3.grid(True, which="both", alpha=0.2)

    plt.tight_layout()
    plt.show()

run_visual_experiment(m=1.0, x_half_range=30)