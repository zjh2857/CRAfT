import sympy as sp
import pandas as pd
import numpy as np

#       
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', '{:.4f}'.format)

def check_activation_functions(n=3, m=5):
    """
                        Nested Sine        
         K = |c_m| / |c_n|^p
    """
    x = sp.symbols('x')
    
    #      p
    p = (m - 1) / (n - 1)
    
    # --- 1.         ---
    functions = {
        "Sin (Lower Bound)": sp.sin(x),
        "Algebraic (Upper Bound)": x / sp.sqrt(1 + x**2),
        "Tanh": sp.tanh(x),
        "Arctan": sp.atan(x),
        "Erf (Error Func)": sp.erf(x),
        "Gudermannian": 2 * sp.atan(sp.exp(x)) - sp.pi/2, # gd(x)
        "ArcSinh": sp.asinh(x), #      
        "X - X^3 (Simple Cubic)": x - x**3 #        
    }
    
    results = []
    
    # --- 2.       ---
    #              K      
    #             
    def get_coeffs(func_expr):
        #         m+1  
        series = sp.series(func_expr, x, 0, m + 2)
        c_n = series.coeff(x, n)
        c_m = series.coeff(x, m)
        return float(abs(c_n)), float(abs(c_m))

    #      (Sin)
    cn_sin, cm_sin = get_coeffs(functions["Sin (Lower Bound)"])
    k_min = cm_sin / (cn_sin ** p)
    
    #      (Algebraic)
    cn_alg, cm_alg = get_coeffs(functions["Algebraic (Upper Bound)"])
    k_max = cm_alg / (cn_alg ** p)
    
    #    min < max (    )
    if k_min > k_max: k_min, k_max = k_max, k_min

    # --- 3.      ---
    print(f"\nAnalyzing Order ({n}, {m}) | Power p = {p:.2f}")
    print(f"Theoretical Interval for K: [{k_min:.4f}, {k_max:.4f}]")
    print("-" * 80)
    
    for name, expr in functions.items():
        try:
            cn, cm = get_coeffs(expr)
            
            #      0 (           )      
            if cn == 0:
                results.append({"Function": name, "Status": "c_n=0 (Undefined)"})
                continue
            if cm == 0:
                k_val = 0
            else:
                k_val = cm / (cn ** p)
            
            #     
            if abs(k_val - k_min) < 1e-6 or abs(k_val - k_max) < 1e-6:
                status = "ON BOUNDARY"
            elif k_min < k_val < k_max:
                status = "INSIDE (Yes)"
            elif k_val < k_min:
                status = "BELOW Lower"
            else:
                status = "ABOVE Upper"
                
            results.append({
                "Function": name,
                f"|c_{n}|": cn,
                f"|c_{m}|": cm,
                "K Value": k_val,
                "Status": status
            })
            
        except Exception as e:
            print(f"Error processing {name}: {e}")

    # --- 4.      ---
    df = pd.DataFrame(results)
    return df

if __name__ == "__main__":
    #    c3 vs c5
    df_35 = check_activation_functions(n=3, m=5)
    print(df_35)
    
    #    c3 vs c7
    print("\n" + "="*80 + "\n")
    df_37 = check_activation_functions(n=3, m=7)
    print(df_37)