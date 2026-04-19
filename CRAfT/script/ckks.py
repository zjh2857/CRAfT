import math
import random
import cmath

random.seed(4)
class Context:
    def __init__(self, N, Q, Delta):
        self.N = N
        self.Q = Q
        self.Delta = Delta

def center_mod(val, Q):
    """      : [0, Q) -> [-Q/2, Q/2) """
    val = val % Q
    if val > Q // 2:
        val -= Q
    return val


def dft(vals, invert=False):
    N = len(vals)
    res = [0j] * N
    sign = 1 if invert else -1
    for k in range(N):
        s = 0j
        for n in range(N):
            angle = sign * 2 * math.pi * k * n / N
            w = cmath.exp(1j * angle)
            s += vals[n] * w
        res[k] = s / N if invert else s
    return res

def encode(slots, ctx):
    N = ctx.N
    half_N = N // 2

    extended = [0j] * N
    if len(slots) > 0: extended[0] = complex(slots[0].real, 0)
    
    for i in range(1, half_N):
        if i < len(slots): extended[i] = slots[i]
        else: extended[i] = 0j
        
    for i in range(1, half_N):
        extended[N - i] = extended[i].conjugate()
        
    coeffs_complex = dft(extended, invert=True)
    
    return [int(round(c.real * ctx.Delta)) % ctx.Q for c in coeffs_complex]

def decode(poly, ctx):
    centered = [center_mod(x, ctx.Q) for x in poly]
    vec_float = [x / ctx.Delta for x in centered]
    freq = dft(vec_float, invert=False)
    return freq[:ctx.N // 2]


def poly_mul(p1, p2, N, Q):
    res = [0] * N
    for i in range(N):
        for j in range(N):
            idx = (i + j) % N
            res[idx] = (res[idx] + p1[i] * p2[j]) % Q
    return res

def poly_add(p1, p2, Q):
    return [(x + y) % Q for x, y in zip(p1, p2)]


def main():
    N = 1024
    Q = 10**16 
    Delta = 1
    ctx = Context(N, Q, Delta)
    
    Period = Q / Delta 

    print(f"---      (Q={Q:.0e}, Period={Period:.0e}) ---")

    # m_slots = [10+0j, 20+0j, 30+0j, 40+0j, 50+0j, 60+0j, 70+0j, 80+0j]
    m_slots = [10000000000000, 0, 0, 0, 0, 0, 0]
    print(f"    : {[int(x.real) for x in m_slots]}")
    
    m_poly = encode(m_slots, ctx)

    s = [random.choice([0, 1]) for _ in range(N)]
    a = [random.randint(0, Q) for _ in range(N)]
    e = [int(random.gauss(0, 0)) for _ in range(N)]
    
    neg_s = [(-x) % Q for x in s]
    neg_as = poly_mul(a, neg_s, N, Q)



    c0 = poly_add(poly_add(neg_as, m_poly, Q), e, Q)

    # print("\n[  ] Decode(c0) ->    3  -> Encode -> Decrypt")
    messy_slots = decode(c0, ctx)
    keep = 1
    truncated_slots = []
    for i in range(len(messy_slots)):
        if i < keep: truncated_slots.append(messy_slots[i])
        else: truncated_slots.append(0j)
    c_new = encode(truncated_slots, ctx)


    # print(messy_slots)
    # truncated_slots[0] = messy_slots[0]
    # truncated_slots[2] = messy_slots[2]


    # m0 = 157068935018770

    # truncated_slots[0] = 0
    # truncated_slots[1] = messy_slots[1]
    # c_new1 = encode(truncated_slots, ctx)
    # # print(c_new1)

    # truncated_slots[0] = m0
    # truncated_slots[1] = 0
    # c_new0 = encode(truncated_slots, ctx)
    # # print(c_new0)


    # truncated_slots[0] = m0
    # truncated_slots[1] = messy_slots[1]
    # c_new01 = encode(truncated_slots, ctx)
    # print(c_new01)

    # for i in range(len(c_new0)):
    #     print(c_new0[i] + c_new1[i] -   c_new01[i])
    # final_poly = poly_add(c_new0, c_new1, Q)
    # print(final_poly)

    as_term = poly_mul(a, s, N, Q)
    final_poly = poly_add(c_new, as_term, Q)


    # for i in range(len(final_poly)):
        # final_poly[i] = 1
    # final_poly[0] = 10**16 
    # final_poly[1] = 10**16 
    # final_poly[2] = 10**16 
    # final_poly[2] = 10**16 

    final_m = decode(final_poly, ctx)
    # print(final_m)
    print("\nSlot |    |     (Raw)     |    (Modulo) |   ")
    print("-" * 65)
    
    for i in range(len(m_slots)):
        orig = m_slots[i].real
        val = final_m[i].real
        

        
        diff = val - orig
        k = round(diff / Period) #         
        val_fixed = val - k * Period
        
        status = "✅ OK" if (i < keep and abs(val_fixed - orig) < 1.0) else "❌ Noise"
        if i >= keep: status = "🗑️ Gone"
        
        print(f" {i}   | {int(orig):<4} | {val:<15.1f} | {val_fixed:<14.1f} | {status}")

    # m_slots = [0, 0, 0, 0, 0, 0, 0]
if __name__ == "__main__":
    main()
