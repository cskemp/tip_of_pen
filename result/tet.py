import numpy as np
import matplotlib.pyplot as plt

lambdas = [0.00001,0.0001,0.001, 0.01, 0.1, 1, 10, 100, 1000]

x = np.linspace(0, 2000, 4000)
plt.figure()

for lam in lambdas:
    y = np.exp(-lam * x)
    plt.plot(x, y, label=f"{lam:g}")

plt.title("Exponential decay: y = exp(-lambda * x)")
plt.xlabel("x")
plt.ylabel("y")
plt.legend(title="lambda")
plt.tight_layout()
plt.show()