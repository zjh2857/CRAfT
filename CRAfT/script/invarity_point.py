import numpy as np
import matplotlib.pyplot as plt

# ==========================================
#                   
# ==========================================
plt.rcParams.update({
    "font.weight": "bold",          #     
    "axes.labelweight": "bold",     #     
    "font.size": 22,                #     
    "axes.labelsize": 30,           #      
    "axes.titlesize": 32,           #     
    "xtick.labelsize": 22,
    "ytick.labelsize": 22,
    "legend.fontsize": 26,
    "axes.linewidth": 4.0,          #     
    "grid.linewidth": 1.5,
    "grid.alpha": 0.3,
    "figure.dpi": 100
})

# 1.      f(x)
def f(x):
    return np.sin((np.pi / 2) * x)

# 2.     
x = np.linspace(0, 1.5, 500)

#     
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
plt.subplots_adjust(wspace=0.25, bottom=0.15)

# ==========================================
#   :     (Cobweb Plot)
# ==========================================
#    f(x)      y=x
ax1.plot(x, f(x), color='#1F77B4', linewidth=4, label=r'$f(x) = \sin(\frac{\pi}{2}x)$')
ax1.plot(x, x, color='black', linestyle='--', linewidth=3, alpha=0.6, label=r'$y = x$')

#       
x_start = 0.05
iterations = 8
px, py = [x_start], [0]
curr_x = x_start

for _ in range(iterations):
    curr_y = f(curr_x)
    px.append(curr_x); py.append(curr_y) #     
    px.append(curr_y); py.append(curr_y) #     
    curr_x = curr_y

#       
ax1.plot(px, py, color='#D62728', linewidth=2.5, marker='o', markersize=6, alpha=0.9, label='Iterative Path')

#       (1, 1)
ax1.scatter([1], [1], color='#2CA02C', s=300, zorder=5, edgecolors='black', linewidth=2)
ax1.text(0.7, 1.15, "Stable Fixed Point\n(1, 1)", color='#2CA02C', fontweight='bold', fontsize=26)

#     
ax1.text(x_start, -0.1, r'$x_0$', color='#D62728', fontsize=28, fontweight='bold')

ax1.set_title("Cobweb Plot Iteration", pad=20)
ax1.set_xlabel("x", labelpad=15)
ax1.set_ylabel("y", labelpad=15)
ax1.grid(True, linestyle='--')
ax1.legend(loc='lower right', frameon=True, shadow=True)


# ==========================================
#   :        f(f(...x))
# ==========================================
#           
comp_colors = ['#1F77B4', '#FF7F0E', '#2CA02C', '#D62728', '#9467BD']
iterations_to_plot = [1, 2, 3, 5, 20]

ax2.plot(x, x, color='black', linestyle='--', linewidth=2, alpha=0.4, label=r'$y=x$')

for i, n in enumerate(iterations_to_plot):
    y_composite = x.copy()
    for _ in range(n):
        y_composite = f(y_composite)
    
    label_text = f'$f^{{{n}}}(x)$' if n > 1 else '$f(x)$'
    ax2.plot(x, y_composite, linewidth=4, color=comp_colors[i], label=label_text)

ax2.set_title("Function Composition Shapes", pad=20)
ax2.set_xlabel("x", labelpad=15)
ax2.set_ylabel("y", labelpad=15)
ax2.grid(True, linestyle='--')
ax2.legend(loc='lower right', frameon=True, shadow=True)

#       
ax2.text(0.1, 1.1, "Curves flatten toward y=1", 
         fontsize=26, style='italic', fontweight='bold',
         bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

#          
plt.tight_layout()
plt.savefig("invarity.pdf", bbox_inches='tight')
plt.show()