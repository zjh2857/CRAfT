import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf

def prove_error():
    # 1.        x     
    #         0      -4   4          
    #    200         
    x = np.linspace(-4, 4, 2000000)

    # ---------------------------------------------------------
    # PART A:        (    "   erf  ")
    # ---------------------------------------------------------
    
    #     : erf(x / sqrt(2))
    target_core = erf(x / np.sqrt(2))
    
    # Tanh   : tanh( sqrt(2/pi) * (x + 0.044715*x^3) )
    sqrt_2_pi = np.sqrt(2 / np.pi)
    coeff = 0.044715
    approx_core = np.tanh(sqrt_2_pi * (x + coeff * x**3))
    
    #            
    error_core = np.abs(target_core - approx_core)
    
    #           
    max_err_core = np.max(error_core)
    max_err_core_loc = x[np.argmax(error_core)]

    # ---------------------------------------------------------
    # PART B:    GeLU    (    )
    # ---------------------------------------------------------
    
    # GeLU    = 0.5 * x * (1 + core_part)
    gelu_exact = 0.5 * x * (1 + target_core)
    gelu_approx = 0.5 * x * (1 + approx_core)
    
    error_gelu = np.abs(gelu_exact - gelu_approx)
    max_err_gelu = np.max(error_gelu)

    # ---------------------------------------------------------
    #     
    # ---------------------------------------------------------
    print("="*40)
    print("      ")
    print("="*40)
    print(f"[ERF   ]")
    print(f"   A: erf(x / sqrt(2))")
    print(f"   B: tanh(sqrt(2/pi) * (x + {coeff}x^3))")
    print(f"      : {max_err_core:.8f} (   {max_err_core:.2e})")
    print(f"     x ≈: {max_err_core_loc:.4f}")
    print("-" * 40)
    print(f"[   GeLU   ]")
    print(f"      : {max_err_gelu:.8f} (   {max_err_gelu:.2e})")
    print("="*40)

    # ---------------------------------------------------------
    #      
    # ---------------------------------------------------------
    plt.figure(figsize=(10, 5))
    
    #    ERF        
    plt.plot(x, error_core, label='Error of ERF part', color='red', linewidth=1.5)
    plt.axhline(max_err_core, color='black', linestyle='--', alpha=0.5, label=f'Max: {max_err_core:.4e}')
    
    #       
    plt.scatter([max_err_core_loc], [max_err_core], color='black', zorder=5)
    plt.text(max_err_core_loc, max_err_core*1.05, f' x≈{max_err_core_loc:.2f}', ha='center')

    plt.title('Absolute Error: Erf(x/sqrt(2)) vs Tanh Approximation')
    plt.xlabel('x')
    plt.ylabel('Absolute Error')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    prove_error()
