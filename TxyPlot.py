import numpy as np 
import math
import matplotlib.pyplot as plt
import pandas as pd

P= 101.33 #kPa
#Temp. in degree celsius
ANTOINE= {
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
R_cal = 1.98720425864083
#Grid resolution
n_points= 2000
def T_from_A_log10(A, B, C, P):
    # invert log10-Antoine: log10(P)=A - B/(T+C)
    return (B / (A - math.log10(P)) - C)+273.15
def psat_A_log10(A,B,C,T):
    T_for_A = T - 273.15
    return 10 ** (A - B / (T_for_A + C))

def gamma_nrtl_binary(x1, T, b12, b21, alpha):
    x1 = min(max(x1, 0.0), 1.0)
    x2 = 1.0 - x1
    if x1 < 1e-12 or x2 < 1e-12:
        return 1.0, 1.0
    tau12 = b12 / (R_cal * T)
    tau21 = b21 / (R_cal * T)
    G12 = math.exp(-alpha * tau12)
    G21 = math.exp(-alpha * tau21)
    ln_g1 = x2**2 * (tau21 * (G21/(x1 + x2*G21))**2 + tau12 * G12 / (x2 + x1*G12)**2)
    ln_g2 = x1**2 * (tau12 * (G12/(x2 + x1*G12))**2 + tau21 * G21 / (x1 + x2*G21)**2)
    return math.exp(ln_g1), math.exp(ln_g2)
def bubble_eq(T, x1):
    P1 = psat_A_log10(**ANTOINE["comp1"], T=T)
    P2 = psat_A_log10(**ANTOINE["comp2"], T=T)
    g1, g2 = gamma_nrtl_binary(x1, T, NRTL["b12"], NRTL["b21"], NRTL["alpha"])
    return x1*g1*P1 + (1.0-x1)*g2*P2 - P
T1 = T_from_A_log10(**ANTOINE["comp1"], P=P)
T2 = T_from_A_log10(**ANTOINE["comp2"], P=P)
Tmin = min(T1, T2)
Tmax = max(T1, T2)

# bisection solver for bubble T
def find_bubble_T(x1, Tmin, Tmax, tol=1e-6, maxit=100):
    a, b = Tmin, Tmax
    fa, fb = bubble_eq(a, x1), bubble_eq(b, x1)
    if fa * fb > 0:
        return None
    for _ in range(maxit):
        c = 0.5*(a + b)
        fc = bubble_eq(c, x1)
        if abs(fc) < 1e-9 or (b - a)/2 < tol:
            return c
        if fa * fc <= 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return None
# sweep composition
x_grid = np.linspace(0.0, 1.0, n_points)
T_bubble = np.full_like(x_grid, np.nan, dtype=float)
y1 = np.full_like(x_grid, np.nan, dtype=float)

for i, x in enumerate(x_grid):
    if x <= 1e-12:
        Tb = T2
        g1, g2 = 1.0, 1.0
    elif x >= 1.0 - 1e-12:
        Tb = T1
        g1, g2 = 1.0, 1.0
    else:
        Tb = find_bubble_T(x, Tmin, Tmax)
        if Tb is None:
            continue
        g1, g2 = gamma_nrtl_binary(x, Tb, NRTL["b12"], NRTL["b21"], NRTL["alpha"])
    P1sat = psat_A_log10(**ANTOINE["comp1"], T=Tb)
    P2sat = psat_A_log10(**ANTOINE["comp2"], T=Tb)
    Pcalc = x*g1*P1sat + (1.0-x)*g2*P2sat
    y1[i] = (x*g1*P1sat)/Pcalc if Pcalc != 0 else np.nan
    T_bubble[i] = Tb
# plotting
mask = ~np.isnan(T_bubble)
plt.figure(figsize=(9,6))
plt.plot(x_grid[mask], T_bubble[mask], label="Bubble T vs x1", linewidth=2.5)
plt.plot(y1[mask], T_bubble[mask], '--', label="Dew T vs y1", linewidth=2.5)
plt.xlabel("Mole fraction of comp 1 (x1 or y1)")
plt.ylabel("Temperature (K)")
plt.title(f"T-x-y at P = {P}")
plt.legend()
plt.grid(alpha=0.4)
plt.tight_layout()
plt.show()
