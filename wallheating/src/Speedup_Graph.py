import numpy as np
import matplotlib.pyplot as plt

P = np.array([1,2,4,8,12,16,20], dtype=float)

static_times  = np.array([458.4799,255.1649,145.4285,86.6203,68.1432,50.1230,44.3474])
dynamic_times = np.array([454.0516,229.5407,114.8757,65.1445,50.4455,42.1166,38.8446])

S_static  = static_times[0]  / static_times
S_dynamic = dynamic_times[0] / dynamic_times

def amdahl(p, F):
    return 1.0 / ((1.0 - F) + F / p)

# Option A: compute F from the last point (p=20). Simple + legit.
def F_from_point(p, S):
    return (p * (1.0 - 1.0 / S)) / (p - 1.0)

F_static  = F_from_point(P[-1], S_static[-1])
F_dynamic = F_from_point(P[-1], S_dynamic[-1])

print("F_static (from P=20) =", F_static)
print("F_dynamic (from P=20) =", F_dynamic)

# 1) Speedup + Amdahl overlay (may overlap, that's fine)
plt.figure(figsize=(8,5))
plt.plot(P, S_static,  'o-', label="Static measured")
plt.plot(P, amdahl(P, F_static),  '--', linewidth=2, label=f"Static Amdahl (F={F_static:.3f})")

plt.plot(P, S_dynamic, 'o-', label="Dynamic measured")
plt.plot(P, amdahl(P, F_dynamic), '--', linewidth=2, label=f"Dynamic Amdahl (F={F_dynamic:.3f})")

plt.xlabel("Number of Workers (P)")
plt.ylabel("Speedup")
plt.title("Measured speedup vs Amdahl model")
plt.grid(True)
plt.legend()
plt.show()

# 2) Residual plot (THIS shows the difference clearly)
res_static  = S_static  - amdahl(P, F_static)
res_dynamic = S_dynamic - amdahl(P, F_dynamic)

plt.figure(figsize=(8,5))
plt.plot(P, res_static,  'o-', label="Static residual")
plt.plot(P, res_dynamic, 'o-', label="Dynamic residual")
plt.axhline(0.0)
plt.xlabel("Number of Workers (P)")
plt.ylabel("Residual (measured - model)")
plt.title("Deviation from Amdahl’s law")
plt.grid(True)
plt.legend()
plt.show()

# 3) Efficiency plot (often clearer than speedup)
E_static  = S_static / P
E_dynamic = S_dynamic / P

plt.figure(figsize=(8,5))
plt.plot(P, E_static,  'o-', label="Static efficiency")
plt.plot(P, E_dynamic, 'o-', label="Dynamic efficiency")
plt.xlabel("Number of Workers (P)")
plt.ylabel("Efficiency = Speedup / P")
plt.title("Parallel efficiency vs workers")
plt.grid(True)
plt.legend()
plt.show()