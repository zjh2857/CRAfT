import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import sympy as sp

def draw_nested_sine():
    # 1.            5    
    x_sym = sp.Symbol('x')
    a_syms = sp.symbols('a1:6')  #    a1, a2, a3, a4, a5
    
    #       : a5*sin(a4*sin(a3*sin(a2*sin(a1*sin(x)))))
    #    a1      a5          
    expr = x_sym
    for i in range(5):
        expr = a_syms[i] * sp.sin(expr)
    
    #            
    f1_expr = sp.diff(expr, x_sym)
    f2_expr = sp.diff(expr, x_sym, 2)
    
    #     NumPy        
    func_np = sp.lambdify([x_sym] + list(a_syms), expr, 'numpy')
    f1_np = sp.lambdify([x_sym] + list(a_syms), f1_expr, 'numpy')
    f2_np = sp.lambdify([x_sym] + list(a_syms), f2_expr, 'numpy')

    # 2.     
    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    #           30%      5    
    plt.subplots_adjust(left=0.1, bottom=0.32, hspace=0.35, top=0.95)
    
    x_vals = np.linspace(-2 * np.pi, 2 * np.pi, 1000)
    init_a = [1.0, 1.0, 1.0, 1.0, 1.0] #     
    
    #     
    line0, = ax0.plot(x_vals, func_np(x_vals, *init_a), 'b-', lw=1.5, label='f(x)')
    line1, = ax1.plot(x_vals, f1_np(x_vals, *init_a), 'r-', lw=1.5, label="f'(x)")
    line2, = ax2.plot(x_vals, f2_np(x_vals, *init_a), 'g-', lw=1.5, label="f''(x)")
    
    #     
    ax0.set_title("5-Layer Nested Sine: $a_5 \sin(a_4 \sin(a_3 \sin(a_2 \sin(a_1 \sin(x)))))$", fontsize=12)
    for ax in [ax0, ax1, ax2]:
        ax.legend(loc='upper right')
        ax.grid(True, linestyle=':', alpha=0.6)
    
    ax2.set_xlabel("x")

    # 3.    5    
    sliders = []
    slider_color = 'lavender'
    for i in range(5):
        #      [ ,  ,  ,  ]
        ax_slider = plt.axes([0.15, 0.22 - i*0.04, 0.7, 0.025], facecolor=slider_color)
        slider = Slider(ax_slider, f'a{i+1}', 0.0, 4.0, valinit=1.0, valfmt='%.2f')
        sliders.append(slider)

    # 4.       
    def update(val):
        #    5         
        current_a = [s.val for s in sliders]
        
        #      
        y0 = func_np(x_vals, *current_a)
        y1 = f1_np(x_vals, *current_a)
        y2 = f2_np(x_vals, *current_a)
        
        #       
        line0.set_ydata(y0)
        line1.set_ydata(y1)
        line2.set_ydata(y2)
        
        #                   
        ax0.set_ylim(np.min(y0)*1.1 - 0.1, np.max(y0)*1.1 + 0.1)
        ax1.set_ylim(np.min(y1)*1.1 - 0.1, np.max(y1)*1.1 + 0.1)
        ax2.set_ylim(np.min(y2)*1.1 - 0.1, np.max(y2)*1.1 + 0.1)
        
        fig.canvas.draw_idle()

    #            
    for s in sliders:
        s.on_changed(update)

    plt.show()

if __name__ == "__main__":
    draw_nested_sine()