import numpy as np
from scipy.optimize import minimize, differential_evolution
import matplotlib.pyplot as plt
from scipy.special import erf

# ==========================================
#                   
# ==========================================
plt.rcParams.update({
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "font.size": 22,                
    "axes.labelsize": 30,
    "axes.titlesize": 28,
    "xtick.labelsize": 22,
    "ytick.labelsize": 22,
    "legend.fontsize": 20,
    "axes.linewidth": 4.0,          
    "grid.linewidth": 1.5,
    "grid.alpha": 0.2,
    "figure.dpi": 100
})

def nested_sine(x, params):
    result = x / params[0]
    sine_params = params[1:]
    for a in sine_params:
        result = a * np.sin(result)
    return result

def minimax_loss_function(params, x_range, y_true):
    y_pred = nested_sine(x_range, params)
    return np.max(np.abs(y_pred - y_true))

def find_optimal_params_minimax(nesting_level, x_range, y_true, func_name):
    n_params = nesting_level + 1
    bounds = [(0.1, 10.0)] * n_params 
    print(f"[{func_name}]          ...")
    
    global_result = differential_evolution(
        minimax_loss_function, bounds, args=(x_range, y_true),
        strategy='best1bin', maxiter=3000, popsize=50, tol=1e-7, disp=False 
    )
    
    local_result = minimize(
        minimax_loss_function, global_result.x, args=(x_range, y_true), 
        method='Nelder-Mead', tol=1e-13,
        options={'maxiter': 5000, 'xatol': 1e-13, 'fatol': 1e-13}
    )
    return local_result

def plot_comparison_log_scale(x_plot, y_true_plot, y_nested_plot, y_poly_plot, 
                              nesting_level, poly_deg, func_name, 
                              nested_fit_err, poly_fit_err, 
                              fit_bounds):
    
    nested_params_count = nesting_level + 1
    poly_params_count = poly_deg + 1
    
    #      (      )
    c_target = '#EEEEEE' #      
    c_nested = '#004488' #    
    c_poly   = '#CC5500' #    
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 14), sharex=True, gridspec_kw={'height_ratios': [1.5, 1]})
    plt.subplots_adjust(hspace=0.35)

    # ---          ---
    # 1.       (           )
    ax1.plot(x_plot, y_true_plot, label=f'Target: {func_name}', 
             linewidth=15, color=c_target, solid_capstyle='round', zorder=1)
    
    # 2.                    zorder   
    ax1.plot(x_plot, y_nested_plot, 
             label=f'Nested Sine (Params={nested_params_count})\nFit MaxErr: {nested_fit_err:.2e}', 
             linestyle='-', linewidth=4, color=c_nested, zorder=3)
    
    ax1.plot(x_plot, y_poly_plot, 
             label=f'Polynomial (Params={poly_params_count})\nFit MaxErr: {poly_fit_err:.2e}', 
             linestyle='-', linewidth=4, color=c_poly, zorder=2, alpha=0.9)
    
    #   
    ax1.axvline(fit_bounds[0], color='gray', linestyle=':', linewidth=3, zorder=0)
    ax1.axvline(fit_bounds[1], color='gray', linestyle=':', linewidth=3, label='Fit Range Boundary', zorder=0)
    ax1.axvspan(x_plot[0], fit_bounds[0], color='gray', alpha=0.1)
    ax1.axvspan(fit_bounds[1], x_plot[-1], color='gray', alpha=0.1)
    
    #     
    ax1.set_title(f'Function Approximation: {nested_params_count} vs {poly_params_count} Params (Fit Range: [{fit_bounds[0]}, {fit_bounds[1]}])')
    ax1.legend(loc='upper left', frameon=True, shadow=True, facecolor='white', framealpha=1)
    ax1.set_ylabel('f(x)', labelpad=15)
    ax1.grid(True, linestyle='--')
    
    # ---         ---
    abs_err_nested = np.abs(y_nested_plot - y_true_plot)
    abs_err_poly = np.abs(y_poly_plot - y_true_plot)
    eps = 1e-16
    
    #           
    ax2.plot(x_plot, abs_err_nested + eps, label='Nested Sine Error', color=c_nested, linewidth=4)
    ax2.plot(x_plot, abs_err_poly + eps, label='Polynomial Error', color=c_poly, linewidth=4)
    
    #           (    Nested)
    ax2.axhline(nested_fit_err, color=c_nested, linestyle=':', linewidth=3, alpha=0.6)
    
    ax2.axvline(fit_bounds[0], color='gray', linestyle=':', linewidth=3)
    ax2.axvline(fit_bounds[1], color='gray', linestyle=':', linewidth=3)
    ax2.axvspan(x_plot[0], fit_bounds[0], color='gray', alpha=0.1)
    ax2.axvspan(fit_bounds[1], x_plot[-1], color='gray', alpha=0.1)

    ax2.set_yscale('log')
    ax2.set_title('Absolute Error (Log Scale) - Shaded area is Extrapolation')
    ax2.legend(loc='lower center', ncol=2, frameon=True, shadow=True)
    ax2.set_xlabel('x', labelpad=15)
    ax2.set_ylabel('|Error|', labelpad=15)
    ax2.grid(True, which="both", ls="--", alpha=0.3) 
    
    #            
    ax2.set_ylim(bottom=1e-12, top=max(np.max(abs_err_nested), np.max(abs_err_poly)) * 2) 
    
    plt.tight_layout()
    plt.savefig("sinvsploy.pdf")
    plt.show()

if __name__ == '__main__':
    #         
    fit_min, fit_max = -3, 3
    x_fit = np.linspace(fit_min, fit_max, 4000)
    padding = (fit_max - fit_min) * 0.2 
    x_plot = np.linspace(fit_min - padding, fit_max + padding, 5000)
    
    nesting_level, poly_degree = 3, 6 
    name = 'Erf'
    target_func = lambda x: erf(x/np.sqrt(2))
    
    y_true_fit = target_func(x_fit)
    result = find_optimal_params_minimax(nesting_level, x_fit, y_true_fit, name)
    
    if result.success:
        nested_fit_max_err = result.fun 
        poly_coeffs = np.polyfit(x_fit, y_true_fit, deg=poly_degree)
        y_poly_fit = np.polyval(poly_coeffs, x_fit)
        poly_fit_max_error = np.max(np.abs(y_poly_fit - y_true_fit))
        
        y_true_plot = target_func(x_plot)
        y_nested_plot = nested_sine(x_plot, result.x)
        y_poly_plot = np.polyval(poly_coeffs, x_plot)
        
        plot_comparison_log_scale(
            x_plot, y_true_plot, y_nested_plot, y_poly_plot, 
            nesting_level, poly_degree, name, 
            nested_fit_max_err, poly_fit_max_error,
            fit_bounds=(fit_min, fit_max)
        )