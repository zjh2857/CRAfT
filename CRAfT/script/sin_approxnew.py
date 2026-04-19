import numpy as np
from scipy.optimize import minimize, differential_evolution
from scipy.special import erf
import time

np.set_printoptions(precision=20)

def nested_sine(x, params):
    result = x / params[0]
    sine_params = params[1:]
    for a in sine_params:
        result = a * np.sin(result)
    return result

def minimax_loss_function(params, x_range, y_true):
    y_pred = nested_sine(x_range, params)
    max_abs_error = np.max(np.abs(y_pred - y_true))
    return max_abs_error

def get_normalized_targets():
    return {
        # 'Sigmoid (Norm)': lambda x: 2 * (1 / (1 + np.exp(-2 * x)) - 0.5),
        'Tanh': np.tanh,
        'Erf': lambda x: erf(np.sqrt(np.pi) / 2 * x),
        # 'Algebraic': lambda x: x / np.sqrt(1 + x**2),
        # 'Gudermannian': lambda x: (2 * np.arctan(np.tanh(np.pi * x / 4))) / (np.pi / 2),
        # 'Arctan (Norm)': lambda x: np.arctan(np.pi * x / 2) / (np.pi / 2)
    }

# ================= GeLU             =================
def true_gelu(x):
    """    GeLU   """
    return 0.5 * x * (1 + erf(x / np.sqrt(2)))

def approx_gelu(x, params):
    """       erf           GeLU     """
    scaled_x = x * np.sqrt(2 / np.pi)
    return 0.5 * x * (1 + nested_sine(scaled_x, params))
# ===============================================================

def find_optimal_params_minimax(nesting_level, x_range, y_true):
    n_params = nesting_level + 1
    bounds = [(0.5, 6.0)] * n_params 
    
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

if __name__ == '__main__':
    # =================      =================
    #           (min, max)
    intervals = [
        (-3.0, 3.0),
        (-4.0, 4.0),
        (-5.0, 5.0)
    ]
    
    #            
    nesting_levels = [2, 3, 4]
    
    #      
    num_points = 2000 
    # ============================================

    targets = get_normalized_targets()
    
    #      (    GeLU Error  )
    header = f"{'Function':<15} | {'Interval':<12} | {'Depth':<5} | {'Max Error':<12} | {'GeLU Error':<12} | {'Time(s)':<7} | {'Params'}"
    print("=" * 125)
    print(header)
    print("-" * 125)
    
    total_start_time = time.time()

    #             x      x     
    for name, func in targets.items():
        for x_min, x_max in intervals:
            x_range = np.linspace(x_min, x_max, num_points)
            y_true = func(x_range)
            
            for depth in nesting_levels:
                start_time = time.time()
                
                #       
                result = find_optimal_params_minimax(depth, x_range, y_true)
                
                elapsed_time = time.time() - start_time
                interval_str = f"[{x_min}, {x_max}]"
                
                if result.success:
                    max_error = result.fun
                    gelu_err_str = "-" #       GeLU   
                    
                    #         Erf      GeLU    
                    if name == 'Erf':
                        y_true_gelu = true_gelu(x_range)
                        y_pred_gelu = approx_gelu(x_range, result.x)
                        gelu_error = np.max(np.abs(y_pred_gelu - y_true_gelu))
                        gelu_err_str = f"{gelu_error:.4e}"
                    
                    #      
                    params_str = ", ".join([f"{p:.5f}" for p in result.x])
                    print(f"{name:<15} | {interval_str:<12} | {depth:<5} | {max_error:<12.4e} | {gelu_err_str:<12} | {elapsed_time:<7.2f} | [{params_str}]")
                else:
                    print(f"{name:<15} | {interval_str:<12} | {depth:<5} | {'FAILED':<12} | {'FAILED':<12} | {elapsed_time:<7.2f} | N/A")
        
        #           
        print("-" * 125)

    total_elapsed = time.time() - total_start_time
    print(f"            : {total_elapsed:.2f}  ")
    print("=" * 125)