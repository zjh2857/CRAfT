import math
import random

# ==========================================
# 1.        (      )
# ==========================================
def vec_dot(v1, v2):
    """         sum(x * conj(y))"""
    return sum(x * y.conjugate() for x, y in zip(v1, v2))

def vec_sub(v1, v2):
    """    """
    return [x - y for x, y in zip(v1, v2)]

def vec_scale(v, s):
    """     """
    return [x * s for x in v]

def vec_norm(v):
    """   L2   """
    return math.sqrt(sum(abs(x)**2 for x in v))

# ==========================================
# 2.      
# ==========================================
class ReverseGenerator:
    def __init__(self, N):
        self.N = N
        #     DFT      (    Coeffs -> Slots)
        # Decode   : z_j = (1/N) * sum(c_k * w^(jk))
        #         1/N       
        self.dft_rows = [] 
        for j in range(self.N):
            row = []
            for k in range(self.N):
                theta = math.pi * (2 * j + 1) * k / self.N
                # w^(jk)
                row.append(complex(math.cos(theta), math.sin(theta)))
            self.dft_rows.append(row)

    def generate_coeffs_first(self, q, zero_slots_indices, target_slot_index):
        """
            :
        1.               zero_slots_indices        
        2.      target_slot_index        
        3.                  q 
        """
        # 1.              (     0  Slot)
        constraints = [self.dft_rows[j] for j in zero_slots_indices]
        
        # 2.               (         Slot)
        #          slot      
        target_vec = self.dft_rows[target_slot_index]
        #   :     target slot          target_vec    
        candidate = [x.conjugate() for x in target_vec]
        
        # 3.    Gram-Schmidt      candidate       constraints    
        #         decode     constraints     slot       0
        for constraint_row in constraints:
            #    candidate   constraint_row     
            # proj = (candidate . constraint) / (constraint . constraint) * constraint
            dot_val = vec_dot(candidate, constraint_row)
            norm_sq = vec_dot(constraint_row, constraint_row).real
            
            factor = dot_val / norm_sq
            projection = vec_scale(constraint_row, factor)
            
            #     
            candidate = vec_sub(candidate, projection)
            
        # 4.     candidate     : Decode       0
        #                   q (     )
        max_c = max(abs(x) for x in candidate)
        scale_factor = q / max_c
        
        final_coeffs = [x * scale_factor for x in candidate]
        
        #                                     
        #      CKKS       /                   
        final_coeffs_real = [x.real for x in final_coeffs]
        max_real = max(abs(x) for x in final_coeffs_real)
        final_coeffs_real = [x * (q / max_real) for x in final_coeffs_real]
        
        return final_coeffs_real

    def decode_check(self, coeffs):
        """
             (Coeffs -> Slots)
                  
          : z_j = (1/N) * sum(c_k * w^(jk))
        """
        slots = []
        for j in range(self.N // 2): #      
            sum_val = 0j
            row = self.dft_rows[j]
            for k in range(self.N):
                sum_val += coeffs[k] * row[k]
            #      N     /        
            slots.append(sum_val / self.N)
        return slots

# ==========================================
# 3.     
# ==========================================
if __name__ == "__main__":
    N = 64
    q = 100.0
    
    #   
    zeros_cnt = 5   #  5    0
    mid_idx = 10    #      10 Slot    
    
    print(f"---        (N={N}, Limit q={q}) ---")
    print(f"  :            {zeros_cnt}   Slot   0       {mid_idx}   Slot ")
    
    generator = ReverseGenerator(N)
    
    # 1.      (    : max(coeffs) = q)
    coeffs = generator.generate_coeffs_first(q, range(zeros_cnt), mid_idx)
    
    print(f"\n[1]       (   5 ):")
    print([round(c, 2) for c in coeffs[:5]])
    print(f"           : {max(abs(c) for c in coeffs):.2f} (   <= {q})")
    
    # 2.     Slot       
    slots = generator.decode_check(coeffs)
    
    print(f"\n[2]      Slot   :")
    
    #         0
    print(f"      {zeros_cnt}   (  0):")
    print([f"{abs(x):.4f}" for x in slots[:zeros_cnt]])
    
    #     
    target_val = abs(slots[mid_idx])
    print(f"          (Index {mid_idx})   : {target_val:.4f}")
    
    # 3.          
    print("\n" + "="*40)
    print("                ")
    print("="*40)
    print(f"    :    <= {q}, Slot      {q}")
    print(f"    :    =  {q}, Slot      {target_val:.2f}")
    
    ratio = q / target_val
    print(f"\n    : {ratio:.2f}  ")
    print(f"    :   sqrt(N) = {math.sqrt(N):.2f}")
    
    print("\n  :")
    print(f"1.               {zeros_cnt}    0       ")
    print(f"2.             {q} Slot        ")
    print(f"3.       Slot    {q}          {ratio:.2f}   -> {q * ratio:.2f} ")
    print("   (      N                    )")