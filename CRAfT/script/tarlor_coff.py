import sympy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def analyze_nested_sin_taylor(max_layers, order=8):
    """
       sin(sin(...(x)))        
    max_layers:       
    order:           (O(x^order))
    """
    x = sympy.symbols('x')
    expr = x
    
    #          
    coeffs_data = []
    
    print(f"{'   (n)':<10} | {'      (   )':<60}")
    print("-" * 80)

    for n in range(1, max_layers + 1):
        # 1.    sin   
        expr = sympy.sin(expr)
        
        # 2.          x=0    
        # .series()       Series    removeO()       
        series_expr = expr.series(x, 0, order).removeO()
        
        # 3.     
        #                 
        poly = sympy.Poly(series_expr, x)
        coeffs = poly.coeffs()
        degrees = poly.monoms() #          [(1,), (3,), (5,)...]
        
        #         
        row = {'n': n}
        for deg, coeff in zip(degrees, coeffs):
            deg_val = deg[0] 
            row[f'coeff_x^{deg_val}'] = float(coeff)
            
        coeffs_data.append(row)
        
        #    5         
        if n <= 5 or n % 5 == 0:
            #            
            idx_str = str(series_expr).replace('**', '^')
            print(f"{n:<10} | {idx_str}")

    return pd.DataFrame(coeffs_data)

# ---      ---
MAX_N = 9  #     20  
ORDER = 8   #     x^7 (   sin          0)

df = analyze_nested_sin_taylor(MAX_N, ORDER)

# ---          ---

# 1.    x^3      
#      sin(x)   x^3     -1/6
#   n    x^3       -n/6
df['theory_x^3'] = -df['n'] / 6.0

print("\n---        ---")
print(df[['n', 'coeff_x^3', 'theory_x^3', 'coeff_x^5']].head(10))

# 2.   
plt.figure(figsize=(12, 5))

#    x^3   
plt.subplot(1, 2, 1)
plt.plot(df['n'], df['coeff_x^3'], 'o-', label='Calculated x^3 Coeff')
plt.plot(df['n'], df['theory_x^3'], 'r--', label='Theory: -n/6')
plt.title('Coefficient of $x^3$ vs Nesting Depth')
plt.xlabel('Nesting Depth (n)')
plt.ylabel('Coefficient Value')
plt.legend()
plt.grid(True)

#    x^5   
plt.subplot(1, 2, 2)
plt.plot(df['n'], df['coeff_x^5'], 'g-s', label='Calculated x^5 Coeff')
plt.title('Coefficient of $x^5$ vs Nesting Depth')
plt.xlabel('Nesting Depth (n)')
plt.ylabel('Coefficient Value')
plt.grid(True)

plt.tight_layout()
plt.show()
