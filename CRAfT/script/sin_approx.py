import numpy as np
from scipy.optimize import minimize, differential_evolution
import matplotlib.pyplot as plt
from scipy.special import erf

np.set_printoptions(precision=20)

def nested_sine(x, params):
    result = x / params[0]
    sine_params = params[1:]
    for a in sine_params:
        result = a * np.sin(result)
    return result

# import numpy as np

def minimax_loss_function(params, x_range, y_true):
    y_pred = nested_sine(x_range, params)
    max_abs_error = np.max(np.abs(y_pred - y_true))
    return max_abs_error


def get_normalized_targets():
    return {
        # 1. Sigmoid (Normalized): 
        #      0.5       2 
        'Sigmoid (Normalized)': lambda x: 2 * (1 / (1 + np.exp(-2 * x)) - 0.5),
        
        # 2. Tanh: 
        #      1      
        'Tanh': np.tanh,
        
        # 3. Erf: 
        #      2/sqrt(pi)       sqrt(pi)/2 
        'Erf': lambda x: erf(np.sqrt(np.pi) / 2 * x),
        
        # # 4. Algebraic: 
        # #      1      
        # 'Algebraic Sigmoid': lambda x: x / np.sqrt(1 + x**2),
        
        # # 5. Gudermannian (Normalized): 
        # #      2/pi       pi/2      x/2      pi*x/4 
        # 'Gudermannian (Normalized)': lambda x: (2 * np.arctan(np.tanh(np.pi * x / 4))) / (np.pi / 2),
        
        # # 6. Arctan (Normalized): 
        # #      1      
        # 'Arctan (Normalized)': lambda x: np.arctan(np.pi * x / 2) / (np.pi / 2)
    }

def find_optimal_params_minimax(nesting_level, x_range, y_true, func_name):
    n_params = nesting_level + 1
    bounds = [(0.5, 6.0)] * n_params #          Arctan       
    
    print(f"[{func_name}]    ...")
    
    # 1. DE   
    global_result = differential_evolution(
        minimax_loss_function, 
        bounds, 
        args=(x_range, y_true),
        strategy='best1bin',
        maxiter=3000,
        popsize=40,
        tol=1e-7,
        mutation=(0.5, 1.0),
        recombination=0.7,
        disp=False 
    )
    
    # 2. NM   
    local_result = minimize(
        minimax_loss_function, 
        global_result.x, 
        args=(x_range, y_true), 
        method='Nelder-Mead',
        tol=1e-12,
        options={'maxiter': 2000, 'xatol': 1e-12, 'fatol': 1e-12}
    )
    
    return local_result

def plot_minimax_results(x_range, y_true, y_nested_sine, nesting_level, func_name):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    ax1.plot(x_range, y_true, label=f'{func_name}', linewidth=4, color='black', alpha=0.3)
    ax1.plot(x_range, y_nested_sine, label=f'Nested Sine (n={nesting_level})', linestyle='--', linewidth=1.5, color='red')
    ax1.set_title(f'Target: {func_name} (Range [-1, 1])')
    ax1.legend()
    ax1.grid(True, alpha=0.5)
    
    error = y_nested_sine - y_true
    max_error = np.max(np.abs(error))
    
    ax2.plot(x_range, error, label='Error', color='blue', linewidth=1.5)
    ax2.axhline(max_error, color='red', linestyle=':', label=f'{max_error:.2e}')
    ax2.axhline(-max_error, color='red', linestyle=':')
    ax2.axhline(0, color='black', linewidth=1)
    
    ax2.set_title(f'Residuals (Max Abs Error: {max_error:.4e})')
    ax2.legend()
    ax2.grid(True, alpha=0.5)
    ax2.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    #           Arctan          -6   6
    x_range = np.linspace(-3, 3, 4000)
    nesting_level = 4
    
    targets = get_normalized_targets()
    
    for name, func in targets.items():
        print("\n" + "="*60)
        y_true = func(x_range)
        
        result = find_optimal_params_minimax(nesting_level, x_range, y_true, name)
        
        if result.success:
            print(f"  : {name}")
            print(f"Max Error: {result.fun:.6e}")
            print(f"Params: {result.x}")
            plot_minimax_results(x_range, y_true, nested_sine(x_range, result.x), nesting_level, name)
        else:
            print(f"  : {name}")
