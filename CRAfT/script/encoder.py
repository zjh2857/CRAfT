import numpy as np

class SimpleCKKSMiner:
    def __init__(self, N, q, scale):
        self.N = N
        self.q = q
        self.scale = scale
        

        self.M = 2 * N
        self.xi = np.exp(1j * 2 * np.pi / self.M)
        
        self.root_for_slot_0 = self.xi ** 1

    def generate_random_poly(self):
        return np.random.randint(0, self.q, self.N)

    def decode_slot_0(self, poly_coeffs):
        centered_coeffs = []
        for c in poly_coeffs:
            if c > self.q // 2:
                centered_coeffs.append(c - self.q)
            else:
                centered_coeffs.append(c)
        
        val = complex(0, 0)
        current_root_pow = complex(1, 0)
        
        for coeff in centered_coeffs:
            val += coeff * current_root_pow
            current_root_pow *= self.root_for_slot_0
            
        decoded_value = val / self.scale
        return decoded_value

    def find_magic_poly(self, target_real=1.0, epsilon=0.1):

        print(f"    ... (N={self.N}, q={self.q}, Scale={self.scale})")
        print(f"  :      ≈ {target_real} + 0j (   {epsilon})")
        
        attempts = 0
        while True:
            attempts += 1
            
            poly = self.generate_random_poly()
            
            res = self.decode_slot_0(poly)
            
            if (abs(res.real - target_real) < epsilon) and (abs(res.imag) < epsilon):
                print(f"\n[  ]    {attempts}          ")
                print("-" * 30)
                print(f"      (Mod {self.q}): {poly}")
                print(f"     (Slot 0): {res:.4f}")
                return poly
            
            if attempts % 10000 == 0:
                print(f"    {attempts}  ...")

N_demo = 4      
q_demo = 100    
scale_demo = 10.0 

miner = SimpleCKKSMiner(N_demo, q_demo, scale_demo)
magic_poly = miner.find_magic_poly()