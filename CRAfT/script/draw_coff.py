import numpy as np
import matplotlib.pyplot as plt
from scipy.special import factorial

# ==========================================
#                 
# ==========================================
# ==========================================
#               +     
# ==========================================
plt.rcParams.update({
    "font.family": "sans-serif",      #        
    "font.weight": "bold",            #     
    "mathtext.default": "regular",    #          ($...$)             
    "font.size": 22,                
    "axes.labelsize": 28,           
    "axes.labelweight": "bold",       #      
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 20,
    "axes.linewidth": 3.5,          
    "grid.linewidth": 1.5,
    "grid.alpha": 0.3,
    "figure.dpi": 100,
    "axes.unicode_minus": False       #          
})

def get_poly_product(A, B, max_order):
    n_samples, _ = A.shape
    C = np.zeros((n_samples, max_order + 1))
    for k in range(max_order + 1):
        term = np.zeros(n_samples)
        for i in range(k + 1):
            term += A[:, i] * B[:, k - i]
        C[:, k] = term
    return C

def get_poly_sine(P, a_k, max_order):
    Q = np.zeros_like(P)
    power_term = P.copy()
    m = 0
    sign = 1.0
    while True:
        odd_idx = 2 * m + 1
        if odd_idx > max_order: break
        coef = sign / factorial(odd_idx)
        Q += coef * power_term
        if (2 * (m + 1) + 1) <= max_order:
            power_term = get_poly_product(power_term, P, max_order)
            power_term = get_poly_product(power_term, P, max_order)
        sign = -sign
        m += 1
    return a_k[:, np.newaxis] * Q

def simulate_nested_sine_arbitrary(n_samples=5000, depths=[2, 3, 5, 8], 
                                    uni_range=(0.1, 4), orders=(3, 5)):
    idx1, idx2 = orders
    max_order = max(idx1, idx2)
    if max_order % 2 == 0: max_order += 1
    
    data_groups = []
    for depth in depths:
        P = np.zeros((n_samples, max_order + 1))
        P[:, 1] = 1.0 
        raw_A = np.random.uniform(uni_range[0], uni_range[1], (n_samples, depth))
        scale_factors = (np.prod(raw_A, axis=1, keepdims=True)) ** (1/depth)
        A_matrix = raw_A / scale_factors
        for k in range(depth):
            P = get_poly_sine(P, A_matrix[:, k], max_order)
        c_x, c_y = P[:, idx1], P[:, idx2]
        mask = np.isfinite(c_x) & np.isfinite(c_y)
        data_groups.append((c_x[mask], c_y[mask]))

    fig, ax = plt.subplots(figsize=(12, 10))
    
    #                   
    custom_colors = ['#1F77B4', '#D62728', '#2CA02C', '#9467BD']
    plots = [] 
    all_x, all_y = [], []
    
    for i, (x_val, y_val) in enumerate(data_groups):
        color = custom_colors[i % len(custom_colors)]
        #       s       25
        sc = ax.scatter(x_val, y_val, s=25, alpha=0.7, 
                        color=color, label=f'Depth {depths[i]}',
                        edgecolors='none')
        plots.append(sc)
        all_x.append(x_val)
        all_y.append(y_val)

    ax.set_xlabel(f'$c_{{{idx1}}}$', labelpad=25)
    ax.set_ylabel(f'$c_{{{idx2}}}$', labelpad=25)
    ax.grid(True, linestyle='--')
    
    #          3
    ax.axhline(0, color='black', linestyle='-', alpha=0.5, linewidth=3)
    ax.axvline(0, color='black', linestyle='-', alpha=0.5, linewidth=3)

    #             
    if all_x and all_y:
        flat_x = np.concatenate(all_x)
        flat_y = np.concatenate(all_y)
        q_min, q_max = 5, 95
        x_lim_min, x_lim_max = np.percentile(flat_x, [q_min, q_max])
        y_lim_min, y_lim_max = np.percentile(flat_y, [q_min, q_max])
        dx = max(x_lim_max - x_lim_min, 0.5)
        dy = max(y_lim_max - y_lim_min, 0.5)
        margin = 0.15
        ax.set_xlim(x_lim_min - dx * margin, x_lim_max + dx * margin)
        ax.set_ylim(y_lim_min - dy * margin, y_lim_max + dy * margin)

    #   
    leg = ax.legend(loc='upper right', fancybox=True, shadow=True, markerscale=2.5)
    
    #     
    lined = {}
    handles = getattr(leg, 'legend_handles', getattr(leg, 'legendHandles', []))
    for leg_line, orig_line in zip(handles, plots):
        leg_line.set_picker(10)
        leg_line.set_alpha(1.0)
        lined[leg_line] = orig_line

    def on_pick(event):
        leg_line = event.artist
        orig_line = lined.get(leg_line)
        if orig_line:
            vis = not orig_line.get_visible()
            orig_line.set_visible(vis)
            leg_line.set_alpha(1.0 if vis else 0.2)
            fig.canvas.draw()

    fig.canvas.mpl_connect('pick_event', on_pick)
    
    plt.tight_layout()
    plt.savefig("c3vsc5.pdf")
    plt.show()

if __name__ == "__main__":
    #         5000
    simulate_nested_sine_arbitrary(n_samples=10000, depths=[2, 3, 5, 8], orders=(3, 5))