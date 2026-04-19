import numpy as np
from scipy.special import erf
import math

# =================      =================
def true_tanh(x):
    return np.tanh(x)

def true_gelu(x):
    return 0.5 * x * (1 + erf(x / np.sqrt(2)))

# =================        (     ) =================
def taylor_deg15_tanh(x):
    """Taylor Series (Degree 15) for Tanh
       Tanh            pi/2 (  1.57) 
      x > 1.57                  
    """
    c = [1, -1/3, 2/15, -17/315, 62/2835, -1382/155925, 21844/6081075, -929569/638512875]
    return (c[0]*x + c[1]*x**3 + c[2]*x**5 + c[3]*x**7 + 
            c[4]*x**9 + c[5]*x**11 + c[6]*x**13 + c[7]*x**15)

def pade_3_2_tanh(x):
    """Padé Approximation [3/2] for Tanh"""
    return (x + (x**3)/15) / (1 + (2*x**2)/5)

def taylor_deg14_gelu(x):
    """Taylor Series (Degree 14) for GeLU around 0"""
    coef = 1.0 / np.sqrt(2 * np.pi)
    # erf(x/sqrt(2))       
    erf_part = (x - (x**3)/6 + (x**5)/40 - (x**7)/336 + 
                (x**9)/3456 - (x**11)/42240 + (x**13)/599040)
    return 0.5 * x + coef * x * erf_part

# =================        (    ) =================
def gelu_tanh_cubic(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

def gelu_fast_sigmoid(x):
    return x / (1 + np.exp(-1.702 * x))

def bolt_gelu(x):
    abs_x = np.abs(x)
    a, b, c = 0.020848611754127593, -0.18352506127082727, 0.5410550166368381
    d, e = -0.03798164612714154, 0.001620808531841547
    poly = a * abs_x**4 + b * abs_x**3 + c * abs_x**2 + d * abs_x + e + 0.5 * x
    cond_upper = x > 2.7
    cond_lower = x < -2.7
    return np.where(cond_upper, x, np.where(cond_lower, 0.0, poly))

def bolt_tanh(x):
    abs_x = np.abs(x)
    a, b, c = -0.013232131886235352, 0.09948747962825866, -0.20093640347818847
    d, e, f = -0.17616532856475706, 1.0542492677156243, -0.0024920889620412097
    poly = a * abs_x**5 + b * abs_x**4 + c * abs_x**3 + d * abs_x**2 + e * abs_x + f
    val = np.where(abs_x > 2.855, 1.0, poly)
    return np.where(x < 0, -val, val)

def bumblebee_gelu(x):
    eps = 1e-5
    a0, a1, a2, a3 = -0.5054031199708174, -0.4222658115198386, -0.1180761295118195, -0.0110341340306157
    p3 = a3 * x**3 + a2 * x**2 + a1 * x + a0
    b0, b1, b2, b4, b6 = 0.0085263215410380, 0.5, 0.3603292692789629, -0.037688200365904, 0.0018067462606141
    p6 = b6 * x**6 + b4 * x**4 + b2 * x**2 + b1 * x + b0
    
    cond1 = x < -5.0
    cond2 = (x >= -5.0) & (x <= -1.97)
    cond3 = (x > -1.97) & (x <= 3.0)
    cond4 = x > 3.0
    return np.select([cond1, cond2, cond3, cond4], [-eps, p3, p6, x - eps])

# =================      =================
def evaluate_max_error(func_approx, func_true, x_range):
    y_pred = func_approx(x_range)
    y_true = func_true(x_range)
    return np.max(np.abs(y_pred - y_true))

if __name__ == "__main__":
    intervals = [(-3.0, 3.0), (-4.0, 4.0), (-5.0, 5.0)]
    num_points = 200000
    
    print("="*50)
    print("1. Tanh      (Taylor Deg 15 & Padé [3/2])")
    print("="*50)
    for x_min, x_max in intervals:
        x = np.linspace(x_min, x_max, num_points)
        err_taylor = evaluate_max_error(taylor_deg15_tanh, true_tanh, x)
        err_pade = evaluate_max_error(pade_3_2_tanh, true_tanh, x)
        print(f"Interval [{x_min}, {x_max}]:")
        print(f"  Taylor (Deg 15) Error: {err_taylor:.4e}")
        print(f"  Padé [3/2] Error:      {err_pade:.4e}")
        
    print("\n" + "="*50)
    print("2. GeLU      (Taylor Deg 14)")
    print("="*50)
    for x_min, x_max in intervals:
        x = np.linspace(x_min, x_max, num_points)
        err_taylor_gelu = evaluate_max_error(taylor_deg14_gelu, true_gelu, x)
        print(f"Interval [{x_min}, {x_max}]:")
        print(f"  Taylor (Deg 14) Error: {err_taylor_gelu:.4e}")

    print("\n" + "="*50)
    print("3.    BumbleBee       ")
    print("="*50)
    x_bumblebee = np.linspace(-5.0, 3.0, num_points)
    err_bumblebee_local = evaluate_max_error(bumblebee_gelu, true_gelu, x_bumblebee)
    print(f"BumbleBee Error in [-5, 3]: {err_bumblebee_local:.4e} (      ~1.5e-2      )")

    print("\n" + "="*50)
    print("4.      (Global Bounded Baselines,      [-10, 10])")
    print("="*50)
    x_global = np.linspace(-10.0, 10.0, num_points)
    
    err_bolt_tanh = evaluate_max_error(bolt_tanh, true_tanh, x_global)
    err_bolt_gelu = evaluate_max_error(bolt_gelu, true_gelu, x_global)
    err_bumblebee_gelu = evaluate_max_error(bumblebee_gelu, true_gelu, x_global)
    err_tanh_cubic = evaluate_max_error(gelu_tanh_cubic, true_gelu, x_global)
    err_fast_sig = evaluate_max_error(gelu_fast_sigmoid, true_gelu, x_global)
    
    print(f"[Tanh] BOLT Error:      {err_bolt_tanh:.4e}")
    print(f"[GeLU] BOLT Error:      {err_bolt_gelu:.4e}")
    print(f"[GeLU] BumbleBee Error: {err_bumblebee_gelu:.4e}")
    print(f"[GeLU] Tanh-Cubic:      {err_tanh_cubic:.4e}")
    print(f"[GeLU] Fast Sigmoid:    {err_fast_sig:.4e}")