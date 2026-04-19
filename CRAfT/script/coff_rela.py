import numpy as np
import matplotlib.pyplot as plt
from scipy.special import factorial

def get_poly_product_matrix(A, B, max_order):
    """        """
    n_samples, _ = A.shape
    C = np.zeros((n_samples, max_order + 1))
    for k in range(max_order + 1):
        term = np.zeros(n_samples)
        for i in range(k + 1):
            term += A[:, i] * B[:, k - i]
        C[:, k] = term
    return C

def get_poly_sine_matrix(P, a_k, max_order):
    """      Q = a * sin(P)"""
    Q = np.zeros_like(P)
    power_term = P.copy() # P^1
    sign = 1.0
    m = 0
    while True:
        odd = 2 * m + 1
        if odd > max_order: break
        coef = sign / factorial(odd)
        Q += coef * power_term
        if (2 * (m + 1) + 1) <= max_order:
            power_term = get_poly_product_matrix(power_term, P, max_order)
            power_term = get_poly_product_matrix(power_term, P, max_order)
        sign = -sign
        m += 1
    return a_k[:, np.newaxis] * Q

def get_limit_coeffs(n, m):
    """
                 
    1. Shallow Limit: sin(x)
    2. Deep Limit: Algebraic Sigmoid x/sqrt(1+x^2)
    """
    #     
    def fact(k): return factorial(k)
    
    # --- 1. Sin Coefficients ---
    # c_k = (-1)^((k-1)/2) / k!
    def get_sin_c(k):
        s = (-1) ** ((k - 1) // 2)
        return s / fact(k)
    
    sin_n = get_sin_c(n)
    sin_m = get_sin_c(m)
    
    # --- 2. Algebraic Coefficients ---
    # f(x) = x * (1+x^2)^(-1/2) = x - 1/2 x^3 + 3/8 x^5 - 5/16 x^7 + 35/128 x^9 ...
    #                 
    alg_map = {
        1: 1.0,
        3: -0.5,
        5: 0.375,         # 3/8
        7: -0.3125,       # -5/16
        9: 0.2734375,     # 35/128
        11: -0.24609375   # -63/256
    }
    alg_n = alg_map.get(n, 0)
    alg_m = alg_map.get(m, 0)
    
    return (sin_n, sin_m), (alg_n, alg_m)

def plot_corrected(orders=(3, 5), n_samples=20000):
    n, m = orders
    max_order = max(n, m)
    if max_order % 2 == 0: max_order += 1
    
    # --- 1.      ---
    depths = [1, 2, 5, 10, 50]
    data_points = []
    
    print(f"Generating data for c{n} vs c{m}...")
    
    for depth in depths:
        # P(x) = x
        P = np.zeros((n_samples, max_order + 1))
        P[:, 1] = 1.0
        
        #    &    
        #                    
        uni_range = (0.1, 4.0) 
        raw_A = np.random.uniform(uni_range[0], uni_range[1], (n_samples, depth))
        scale = (np.prod(raw_A, axis=1, keepdims=True)) ** (1/depth)
        A = raw_A / scale
        
        for k in range(depth):
            P = get_poly_sine_matrix(P, A[:, k], max_order)
            
        x_vals = P[:, n]
        y_vals = P[:, m]
        
        #     
        mask = (np.abs(x_vals) < 5) & (np.abs(y_vals) < 5)
        data_points.append((depth, x_vals[mask], y_vals[mask]))

    # --- 2.      ---
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(depths)))
    
    #     X        
    all_x = np.concatenate([d[1] for d in data_points])
    min_x, max_x = np.min(all_x), np.max(all_x)
    
    #     
    for i, (depth, x_v, y_v) in enumerate(data_points):
        ax.scatter(x_v, y_v, s=3, color=colors[i], alpha=0.6, label=f'Depth {depth}')

    # --- 3.        (   ) ---
    #       x  
    x_line = np.linspace(min_x, max_x, 1000)
    
    #       
    (sn, sm), (an, am) = get_limit_coeffs(n, m)
    power = (m - 1) / (n - 1)
    
    #    K    K = c_m / |c_n|^p
    #       y = K * |x|^p
    #        K                    x          
    
    K_sin = sm / (np.abs(sn) ** power)
    K_alg = am / (np.abs(an) ** power)
    
    y_sin = K_sin * (np.abs(x_line) ** power)
    y_alg = K_alg * (np.abs(x_line) ** power)
    
    #               
    ax.plot(x_line, y_sin, color='black', linestyle='--', linewidth=2.5, label='Limit: Sin (Shallow)')
    ax.plot(x_line, y_alg, color='red', linestyle='--', linewidth=2.5, label='Limit: Algebraic (Deep)')

    # --- 4.      ---
    ax.set_title(f'Coefficient Constraint: $c_{{{m}}}$ vs $c_{{{n}}}$', fontsize=16)
    ax.set_xlabel(f'$c_{{{n}}}$ (Order {n})', fontsize=14)
    ax.set_ylabel(f'$c_{{{m}}}$ (Order {m})', fontsize=14)
    
    #      (       )
    pct = 98
    ax.set_xlim(np.percentile(all_x, 100-pct), np.percentile(all_x, pct))
    # Y                 
    all_y = np.concatenate([d[2] for d in data_points])
    y_limits = np.concatenate([all_y, y_sin, y_alg])
    #            Inf
    valid_y = y_limits[np.isfinite(y_limits)]
    ax.set_ylim(np.percentile(valid_y, 100-pct), np.percentile(valid_y, pct))

    ax.legend(fontsize=12, loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    #                         
    
    #    1: c3 vs c5 (            )
    # plot_corrected(orders=(3, 5))
    
    #    2: c3 vs c7 (                      )
    plot_corrected(orders=(3, 5))