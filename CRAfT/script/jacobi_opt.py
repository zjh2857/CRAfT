import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.special import erf


def nested_sine(x, params):
    b = params[0]
    a_vars = params[1:]
    res = b * x
    for a in a_vars:
        res = a * np.sin(res)
    return res

def solve_universal_fitting(n, x_min, x_max, target_func, num_stages=5):
    current_guess = np.array([1.0] + [1.0] * n)
    anchor = max(x_min, min(x_max, 0.0))
    fractions = np.linspace(0.2, 1.0, num_stages)
    
    for fraction in fractions:
        stage_min = anchor + (x_min - anchor) * fraction
        stage_max = anchor + (x_max - anchor) * fraction
        stage_width = stage_max - stage_min
        
        if stage_width < 1e-5:
            stage_min, stage_max = anchor - 0.1, anchor + 0.1 
            stage_width = 0.2
            
        num_points = int(max(100, 20 * stage_width))
        x_data = np.linspace(stage_min, stage_max, num_points)
        y_target = target_func(x_data)
        
        res = least_squares(
            fun=lambda p: nested_sine(x_data, p) - y_target,
            x0=current_guess,
            jac='2-point', 
            method='trf',
            loss='soft_l1'
        )
        current_guess = res.x 
        
    return res.x


def evaluate_and_plot(x_min, x_max, target_type="erf", n_list=[2, 4, 8, 12]):
    if target_type == "tanh":
        target_func = np.tanh
        target_name = "tanh(x)"
    elif target_type == "erf":
        target_func = lambda x: erf(x / np.sqrt(2.0))
        target_name = "erf(x / sqrt(2))"
    else:
        raise ValueError("error")

    padding = (x_max - x_min) * 0.1
    plot_min, plot_max = x_min - padding, x_max + padding
    x_plot = np.linspace(plot_min, plot_max, 1000)
    y_target_plot = target_func(x_plot)

    x_dense = np.linspace(x_min, x_max, 100000)
    y_target_dense = target_func(x_dense)

    if target_type == "erf":
        true_gelu_dense = 0.5 * x_dense * (1.0 + y_target_dense)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12), gridspec_kw={'height_ratios': [2, 1]})
    ax1.plot(x_plot, y_target_plot, 'k-', linewidth=3, label=f'Target: {target_name}')

    for n in n_list:
        best_params = solve_universal_fitting(n, x_min, x_max, target_func)
        
        params_list = best_params.tolist()
        
        y_fit_dense = nested_sine(x_dense, best_params)
        max_err_base = np.max(np.abs(y_fit_dense - y_target_dense))
        

        
        if target_type == "erf":
            fit_gelu_dense = 0.5 * x_dense * (1.0 + y_fit_dense)
            max_err_gelu = np.max(np.abs(true_gelu_dense - fit_gelu_dense))
        
        y_fit_plot = nested_sine(x_plot, best_params)
        ax1.plot(x_plot, y_fit_plot, alpha=0.8, label=f'Fit n={n}')
        error_plot = np.abs(y_fit_plot - y_target_plot)
        ax2.semilogy(x_plot, np.clip(error_plot, 1e-15, None), alpha=0.8, label=f'Error n={n}')

    for ax in (ax1, ax2):
        ax.axvline(x_min, color='gray', linestyle='--', label=f'Eval Bound x={x_min}')
        ax.axvline(x_max, color='gray', linestyle='--', label=f'Eval Bound x={x_max}' if ax==ax1 else "")
        ax.set_xlim(plot_min, plot_max)
        ax.grid(True, linestyle= "-.", alpha=0.5)

    ax1.set_title(f'Curve Fitting: Nested Sine vs {target_name}')
    ax1.set_ylim(-1.5, 1.5)
    ax1.legend(loc='upper left')

    ax2.set_title(f'Max Absolute Error (Base Function Error)')
    ax2.set_xlabel('x')
    ax2.set_ylabel('Absolute Error (Log)')
    handles, labels = ax2.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax2.legend(by_label.values(), by_label.keys(), loc='upper left')

    plt.tight_layout()
    plt.show()


user_x_min = -30.0  
user_x_max =  30.0

evaluate_and_plot(user_x_min, user_x_max, target_type="tanh", n_list=[2, 4, 8, 12])

evaluate_and_plot(user_x_min, user_x_max, target_type="erf",  n_list=[2, 4, 8, 12, 14])