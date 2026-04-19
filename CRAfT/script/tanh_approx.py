import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf
x=np.linspace(-3,3,1000)
a=np.sqrt(2/np.pi)
b=0.044715
gelu_approx=0.5*x*(1+np.tanh(a*(x+b*x**3)))
gelu_exact=x*0.5*(1+erf(x/np.sqrt(2)))
plt.plot(x,np.abs(gelu_exact-gelu_approx))
plt.show()