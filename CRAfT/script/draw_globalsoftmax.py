import numpy as np
import matplotlib.pyplot as plt

def plot_fx(A_values=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0]):
    #    x   
    x = np.linspace(-8, 8, 500)
    
    # 1.          
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 2.         jet colormap
    colors = plt.cm.jet(np.linspace(0.1, 0.9, len(A_values)))
    
    for i, A in enumerate(A_values):
        y = np.exp(x) / (A + np.exp(x))
        ax.plot(x, y, color=colors[i], linewidth=2, label=f'A = {A}')

    # 3.            (   LaTeX     )
    ax.set_xlabel('$x$', fontsize=14)
    ax.set_ylabel(r'$f(x) = \frac{e^x}{A + e^x}$', fontsize=14)
    
    # 4.               
    ax.grid(True, alpha=0.15)
    ax.axhline(0, color='black', linestyle='-', alpha=0.3, linewidth=1)
    ax.axvline(0, color='black', linestyle='-', alpha=0.3, linewidth=1)

    #               
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(-0.05, 1.05)

    # 5.           (      )
    ax.legend(loc='upper left', fancybox=True, shadow=True, fontsize=12)

    # 6.             
    plt.tight_layout()
    plt.savefig("fx_plot.pdf")
    plt.show()

if __name__ == "__main__":
    plot_fx()