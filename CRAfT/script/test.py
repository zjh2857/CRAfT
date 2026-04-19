import numpy as np

# ==========================================
# 1.     
# ==========================================
#          
small_vector = [1, 2, 3, 4]
N = len(small_vector)

# NTT        (998244353)
MOD = 998244353
G = 3 #   

# ==========================================
# 3.    INTT (       ) -    
# ==========================================
def naive_intt(vec, mod, g):
    """
                 O(N^2) IDFT    
          O(N log N)   INTT      
      : a_k = N^(-1) * sum(y_j * g^(-jk)) mod P
    """
    n = len(vec)
    #      
    n_inv = pow(n, mod - 2, mod)       # N    
    g_inv = pow(g, mod - 2, mod)       #      
    
    #          omega_inv = g^(-(P-1)/N) = (g_inv)^((P-1)/N)
    omega_inv = pow(g_inv, (mod - 1) // n, mod)
    
    result = []
    for k in range(n):
        current_val = 0
        for j in range(n):
            #     
            exponent = (j * k) % (n) #       n
            # w = omega_inv ^ (j*k)
            w = pow(omega_inv, j * k, mod) 
            
            term = (vec[j] * w) % mod
            current_val = (current_val + term) % mod
            
        #      1/N
        result.append((current_val * n_inv) % mod)
    return result

intt_result = naive_intt(small_vector, MOD, G)


print(f"2. INTT (  {MOD})   :")
print("  :")
for x in intt_result:
    #              
    print(f"  {x}")

print("-" * 50)
print("  :")
avg_ntt = np.mean(intt_result)
print(f"INTT     : {avg_ntt:.0f}")
