#P-x-y using NRTL(binary system) at T=333.15K
import numpy as np
import math
import matplotlib.pyplot as plt
import pandas as pd

T= 333.15 #Kelvin
Antoine= {
    #Acetone(1)
    "comp1" : {"A": 14.3145, "B": 2756.22, "C": -45.090},
    #Water(2)
    "comp2" : {"A":16.3872, "B":3885.70, "C":-42.980}
}
NRTL={
    "b12": 631.05,
    "b21": 1197.41,
    "alpha": 0.5343
}

#Conversion of b(cal/mol) --> tau
R_cal= 1.98720425864 #cal/(mol*K)
T=333.15  #K
tau12= NRTL["b12"]/(R_cal*T)
tau21= NRTL["b21"]/(R_cal*T)
alpha= NRTL["alpha"]

print(f"  tau12 = {tau12:.6f}")
print(f"  tau21 = {tau21:.6f}")
print(f"  alpha = {alpha:.6f}")

def antoine_psat(A,B,C,T):
    return 10**(A-B/(T+C))  #Raised to power 10

p1_sat= antoine_psat(**Antoine["comp1"], T=T)
p2_sat= antoine_psat(**Antoine["comp2"], T=T)
print(f"  P1_sat = {p1_sat:.6f}")
print(f"  P2_sat = {p2_sat:.6f}")

def compute_gij(alpha, tau):
    return math.exp(-alpha * tau)

def gamma_nrtl_binary(x1,tau12,tau21,alpha,eps=1e-12):
    if x1<0.0:
        x1=0.0
    if x1>1.0:
        x1=1.0
    x2= 1.0-x1
    if x1<= eps:
        return 1.0,1.0
    if x2<=eps:
        return 1.0,1.0
    
    G12= math.exp(-alpha*tau12)
    G21= math.exp(-alpha*tau21)

    A1= tau21* (G21/(x1+x2*G21))**2
    B1= tau12* (G12/(x2+x1*G12))**2
    ln_gamma1= x2**2 *(A1+B1)

    A2 = tau12 * (G12 / (x2 + x1 * G12))**2
    B2 = tau21 * G21 / (x1 + x2 * G21)**2
    ln_gamma2 = x1**2 * (A2 + B2)

    gamma1= math.exp(ln_gamma1)
    gamma2= math.exp(ln_gamma2)
    return gamma1,gamma2

#Grid
n_points= 2001
x1_grid= np.linspace(0.0,1.0,n_points)
P_vals = np.zeros_like(x1_grid)
y1_vals = np.zeros_like(x1_grid)
gamma1_vals = np.zeros_like(x1_grid)
gamma2_vals = np.zeros_like(x1_grid)

for i,x1 in enumerate(x1_grid):
    x2= 1.0-x1
    gamma1,gamma2= gamma_nrtl_binary(x1,tau12,tau21,alpha)
    gamma1_vals[i]=gamma1
    gamma2_vals[i]= gamma2

    #modified Roult's law
    P= x1*gamma1*p1_sat + x2*gamma2*p2_sat
    P_vals[i]=P

    #Vapor Mole Fraction y1
    if P>0:
        y1= (x1*gamma1*p1_sat)/P
    else: #When P is zero(at exact pure component if psat=0) 
        y1= 0.0 if x1==0 else 1.0
    y1_vals[i]=y1

#Basic check
if np.isnan(P).any() or np.isnan(y1).any():
    print("NaN detected — check your Antoine or NRTL parameters")

#Plot P vs x(liquid) and P vs y(vapor)
plt.figure(figsize=(9,6))
plt.plot(x1_grid,P_vals,label="P vs x1(liquid)", linewidth=2.5)
#'--' dashed line style (to distinguish vapor from liquid curve).
plt.plot(y1_vals, P_vals, '--', label='P vs y1 (vapor)', linewidth=2.5)
plt.xlabel('Mole fraction of component 1 (x1 or y1)')
plt.ylabel('Pressure (kPa)')
plt.title(f'P-x-y at T = {T} K (NRTL, b_ij -> tau)') 
#This puts a small box (usually top-right corner) labeling the curves:“P vs x₁ (liquid)” and “P vs y₁ (vapor).”
plt.legend() 
#Adds grid lines for better readability — especially useful for reading P values at given x or y.
plt.grid(True) 
#Adds grid lines for better readability — especially useful for reading P values at given x or y.
plt.tight_layout() 
#Displays the plot.
plt.show()

