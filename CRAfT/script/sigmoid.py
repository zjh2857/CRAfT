import numpy as np
import matplotlib.pyplot as plt
import sympy as sp

# 1.    sympy    Sigmoid        
x_sym = sp.symbols('x')
sigmoid_sym = 1 / (1 + sp.exp(-x_sym))

#         5        
functions_sym = [sigmoid_sym]
for i in range(1, 6):
    functions_sym.append(sp.diff(functions_sym[-1], x_sym))

# 2.   sympy        numpy      
functions_num = [sp.lambdify(x_sym, f, 'numpy') for f in functions_sym]

# 3.       
x_vals = np.linspace(-10, 10, 1000)
labels = ['Sigmoid', '1st Deriv', '2nd Deriv', '3rd Deriv', '4th Deriv', '5th Deriv']
colors = ['black', 'red', 'blue', 'green', 'orange', 'purple']
linestyles = ['-', '--', '-.', ':', (0, (3, 5, 1, 5)), (0, (1, 1))]

# 4.   
plt.figure(figsize=(12, 8))

for i, (f_num, label, color, style) in enumerate(zip(functions_num, labels, colors, linestyles)):
    y_vals = f_num(x_vals)
    #                 0  numpy        array
    if np.isscalar(y_vals):
        y_vals = np.full_like(x_vals, y_vals)
        
    plt.plot(x_vals, y_vals, label=label, color=color, linestyle=style, linewidth=2)

# 5.     
plt.title('Sigmoid Function and its First 5 Derivatives', fontsize=16)
plt.xlabel('x', fontsize=12)
plt.ylabel('f(x)', fontsize=12)
plt.axhline(0, color='black', linewidth=0.5)  # x   
plt.axvline(0, color='black', linewidth=0.5)  # y   
plt.grid(True, which='both', linestyle='--', alpha=0.5)
plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
plt.tight_layout()

#     
plt.show()