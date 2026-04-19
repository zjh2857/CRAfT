import numpy as np
import matplotlib.pyplot as plt

def verify_error_propagation():
    # 1.     
    #       2*pi
    TRUE_SHIFT = 2 * np.pi
    #         
    APPROX_SHIFT = 2 * 3.1415926
    
    #             (    )
    delta = APPROX_SHIFT - TRUE_SHIFT
    print(f"   B           delta: {delta:.2e}")
    
    # 2.     
    dim = 20           #     
    steps = 100        #           
    np.random.seed(42) #       
    
    #      (    )
    x0 = np.random.randn(dim)
    
    # 3.             A
    #            (Orthogonal,       )
    H, _ = np.linalg.qr(np.random.randn(dim, dim))
    
    # Case 1:      (    > 1)      cos                   2.0
    M_expand = H * 2.0 
    
    # Case 2:      (    = 1)    /  
    M_neutral = H * 1.0
    
    # Case 3:      (    < 1) 
    M_shrink = H * 0.5

    matrices = {
        "Expansion (x2.0)": M_expand,
        "Neutral (x1.0)": M_neutral,
        "Contraction (x0.5)": M_shrink
    }

    results = {}

    for name, M in matrices.items():
        #             
        x_clean = x0.copy()
        x_dirty = x0.copy()
        
        error_history = []
        
        for i in range(steps):
            # ---    A:      ---
            x_clean = M @ x_clean
            x_dirty = M @ x_dirty
            
            # ---    B:      ---
            # Clean:    sin   
            x_clean = np.sin(x_clean)
            
            # Dirty:             2pi (     )
            #        : sin( input + 2*3.1415926 )
            x_dirty = np.sin(x_dirty + APPROX_SHIFT)
            
            #               (L2 Norm)
            diff = np.linalg.norm(x_clean - x_dirty)
            error_history.append(diff)
            
        results[name] = error_history

    # 4.   
    plt.figure(figsize=(10, 6))
    for name, errors in results.items():
        plt.plot(errors, label=name, marker='.', markersize=4)
        
    plt.yscale('log') #                      
    plt.xlabel('Step (Iterations)')
    plt.ylabel('Error (L2 Norm, Log Scale)')
    plt.title('Error Propagation: 2*3.1415926 vs 2*pi')
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    verify_error_propagation()
