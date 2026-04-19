import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution

def target_func(x, m):
    #            e^x   
    return 1 / (1 + m * np.exp(-x))

def nested_sine_model(x, params):
    #   : [b, c, vertical_scale, offset, a0, a1, ..., an]
    b, c, v_scale, offset = params[0:4]
    nest_params = params[4:]
    
    val = b * x - c
    for a in nest_params:
        val = a * np.sin(val)
    
    #             
    return v_scale * val + offset

def objective(params, x_data, y_true):
    y_pred = nested_sine_model(x_data, params)
    #    L-infinity (Max Error)
    return np.max(np.abs(y_true - y_pred))

def analyze_m_variation(m_list=[0.1, 1, 10, 100], depth=3):
    fig, axes = plt.subplots(len(m_list), 2, figsize=(15, 5 * len(m_list)))
    
    for i, m in enumerate(m_list):
        # 1.          ln(m)            10    
        center = np.log(m)
        x_range = (center - 8, center + 8)
        x_data = np.linspace(x_range[0], x_range[1], 1000)
        y_true = target_func(x_data, m)

        # 2.     
        #      b     , c     , v_scale   offset        [0,1]
        bounds = [
            (0.1, 2.0),      # b:     
            (-20, 20),       # c:      (  m    c    )
            (0.4, 0.6),      # v_scale:   sine     [-1,1]      0.5  
            (0.4, 0.6),      # offset:     0.5      [0,1]
        ] + [(-2, 2)] * (depth + 1) # a_i     

        res = differential_evolution(objective, bounds, args=(x_data, y_true), tol=1e-4)
        y_pred = nested_sine_model(x_data, res.x)
        
        # 3.           
        axes[i, 0].plot(x_data, y_true, 'k--', label=f'Target (m={m})', alpha=0.6)
        axes[i, 0].plot(x_data, y_pred, 'r-', label='Nested Sine Approx')
        axes[i, 0].set_title(f'Fitting at m={m} (Center x={center:.2f})')
        axes[i, 0].legend()
        axes[i, 0].grid(True)

        # 4.           
        error = y_true - y_pred
        axes[i, 1].plot(x_data, error, 'g-')
        axes[i, 1].set_title(f'Max Absolute Error: {np.max(np.abs(error)):.5f}')
        axes[i, 1].fill_between(x_data, error, color='g', alpha=0.2)
        axes[i, 1].grid(True)
    
    plt.tight_layout()
    plt.show()

#     

analyze_m_variation(m_list=[0.1, 1, 50, 500], depth=3)