from mpmath import mp
from random import randint
#           
mp.dps = 5000 

pi_cases = [10, 50, 100, 1000, 2000]

for n in pi_cases:
    #   
    pi_truncated = mp.mpf(mp.nstr(1.234, n))
    
    #   
    t = 1
    for i in range(1000):

        pi_truncated = mp.mpf(mp.nstr(pi_truncated, n//2))
        t = t * 3 % 7
        if(t < 3):    
            pi_truncated = mp.sin(pi_truncated)
        else:
            pi_truncated = mp.cos(pi_truncated)

    #                         
    print(f"Pi  : {n:<5} Sin  : {mp.nstr(pi_truncated, 100)}") 
