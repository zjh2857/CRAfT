import streamlit as st
import sympy as sp

def main():
    st.set_page_config(page_title="        (   )", layout="wide")
    
    st.title("            (    )")
    st.markdown(r"""
    **       **
    $$f(x) = a_n \sin(\dots a_3 \sin(a_2 \sin( \mathbf{a_1 x} )) \dots)$$
    
    *   **$a_1$**        **      ** 
    *      $n$          
    
    **    **    $\frac{c_5}{c_3^2}$ 
    **     ** $\prod_{i=1}^n a_i = 1$
    """)

    # --- Sidebar    ---
    st.sidebar.header("    ")
    
    # 1.      n
    #        2    f(x) = a1*x         c3, c5
    depth = st.sidebar.number_input("     (n)", min_value=2, max_value=50, value=2, step=1)
    
    # 2.       
    st.sidebar.subheader(f"     a_1 ~ a_{depth-1}")
    st.sidebar.caption("a_1        (     )")
    
    a_values = []
    product_prev = 1.0
    
    #    n-1    
    for i in range(depth - 1):
        #               (a1)     2.0       sin(2x)
        default_val = 2.0 if i == 0 else 1.0
        
        val = st.sidebar.slider(
            f"a_{i+1}", 
            min_value=0.1, 
            max_value=20.0, 
            value=default_val, 
            step=0.1,
            format="%.1f"
        )
        a_values.append(val)
        product_prev *= val
            
    #        a        1    
    if product_prev == 0:
        a_last = 0
    else:
        a_last = 1.0 / product_prev
    a_values.append(a_last)

    # ---       ---
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("    ")
        
        #       
        equation_str = "a_{" + str(depth) + "} \\sin(\\dots "
        if depth > 2:
            equation_str += "a_2 \\sin("
        equation_str += "a_1 x"
        if depth > 2:
            equation_str += ")"
        equation_str += "\\dots )"
        
        st.latex(f"f(x) = {equation_str}")
        
        st.info("                   1 ")
        st.latex(fr"a_{{{depth}}} = \frac{{1}}{{\prod_{{i=1}}^{{{depth-1}}} a_i}} \approx {a_values[-1]:.6f}")
        
        with st.expander("     a  "):
            st.write(a_values)

    # ---        (   ) ---
    with col2:
        st.subheader("    ")
        
        x = sp.Symbol('x')
        
        # ---         ---
        #      current_expr = x (        a1*sin(x))
        #      current_expr = a1 * x (       )
        current_expr = a_values[0] * x
        
        progress_bar = st.progress(0)
        
        try:
            # ---        ---
            #         a_values[0]     a_values[1]     
            #        sin      
            remaining_coeffs = a_values[1:]
            
            if not remaining_coeffs:
                #               min_value=2
                pass
            
            for idx, a in enumerate(remaining_coeffs):
                #     : next = a * sin(prev)
                current_expr = a * sp.sin(current_expr)
                
                #      
                current_expr = current_expr.series(x, 0, 7).removeO()
                
                progress_bar.progress((idx + 1) / len(remaining_coeffs))

            #     
            c1 = float(current_expr.coeff(x, 1))
            c3 = float(current_expr.coeff(x, 3))
            c5 = float(current_expr.coeff(x, 5))
            
            #      
            if abs(c1 - 1.0) > 1e-6:
                st.warning(f"   c1 = {c1}     1.0        ")

            st.latex(fr"f(x) \approx x + ({c3:.5f})x^3 + ({c5:.5f})x^5 + \dots")
            
            # ---         ---
            if depth == 2 and abs(a_values[0] - 2.0) < 1e-5:
                st.success("          0.5 sin(2x)       c3 = -0.666..., c5 = 0.133...")

            # ---      ---
            st.markdown("###     ")
            
            if abs(c3) < 1e-15:
                st.error("c3     0 (        )        ")
            else:
                denominator = c3 ** 2
                target_value = c5 / denominator
                
                col_res1, col_res2 = st.columns(2)
                with col_res1:
                    st.write(f"**c3**: `{c3:.6f}`")
                    st.write(f"**c5**: `{c5:.6f}`")
                
                with col_res2:
                    st.latex(fr"\frac{{c_5}}{{c_3^2}} = \boxed{{{target_value:.6f}}}")

                #     
                st.markdown("---")
                if depth == 2:
                    st.caption("     n=2 (      a2*sin(a1*x))       0.3")
                else:
                    st.caption(f"  n={depth}     a=1            ")

        except Exception as e:
            st.error(f"    : {e}")

if __name__ == "__main__":
    main()
