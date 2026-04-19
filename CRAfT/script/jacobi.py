import sympy

def prove_fitting_capacity(n_depth):
    print(f"\n---          n = {n_depth} ---")
    
    # 1.       
    x = sympy.symbols('x')
    b = sympy.symbols('b')
    a = sympy.symbols(f'a1:{n_depth+1}')  # a1, a2, ..., an
    params = (b,) + a
    
    # 2.       : a_n * sin(a_{n-1} * sin(... a1 * sin(bx) ...))
    expr = b * x
    for i in range(n_depth):
        expr = a[i] * sympy.sin(expr)
    
    # 3.          (   : 1, 3, ..., 2n+1)
    #     2n+2        2n+1  
    order = 2 * n_depth + 2
    taylor_poly = sympy.series(expr, x, 0, order).removeO()
    
    coeffs = []
    for i in range(n_depth + 1):
        power = 2 * i + 1
        #    x^power    
        c = taylor_poly.coeff(x, power)
        coeffs.append(c)
        print(f"c_{power} = {c}")

    # 4.        
    # J_ij = d(c_i) / d(param_j)
    jacobian_matrix = sympy.Matrix([[sympy.diff(c, p) for p in params] for c in coeffs])
    
    # 5.      
    det_val = jacobian_matrix.det()
    
    print("\n      (Jacobian Matrix):")
    sympy.pprint(jacobian_matrix)
    
    print("\n         (Determinant):")
    simplified_det = sympy.simplify(det_val)
    sympy.pprint(simplified_det)
    
    # 6.          0
    #         0          
    test_subs = {b: 1}
    for i, val in enumerate(a):
        test_subs[val] = i + 2 # a1=2, a2=3...
        
    num_det = simplified_det.subs(test_subs)
    print(f"\n      {test_subs}       : {num_det}")
    
    if num_det != 0:
        print(f"  :       0            {2*n_depth+1}      ")
    else:
        print("  :     0          ")

#    n=1 (   b, a1) ->    3  
prove_fitting_capacity(1)

#    n=2 (   b, a1, a2) ->    5  
prove_fitting_capacity(2)

#    n=3 (   b, a1, a2, a3) ->    7  
prove_fitting_capacity(3)