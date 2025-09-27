import os
import numpy as np
import matplotlib.pyplot as plt

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

# --- Señales continuas ---
t = np.linspace(-0.5, 2.0, 2000)
x_seno = np.sin(2*np.pi*5*t)               # seno 5 Hz
h = np.exp(-t) * (t >= 0)                  # h(t)=e^{-t}u(t)

# guardar seno
plt.figure(figsize=(7,3))
plt.plot(t, x_seno); plt.title("x(t)=sin(2π·5·t)"); plt.grid(True)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "seno.png")); plt.close()

# convolución continua (numérica)
dt = t[1]-t[0]
y = np.convolve(x_seno, h) * dt
t_y = np.linspace(t[0]+t[0], t[-1]+t[-1], len(y))
plt.figure(figsize=(7,3))
plt.plot(t_y, y); plt.title("y(t)=x*h (conv num.)"); plt.grid(True)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "salida_continua.png")); plt.close()

# --- Señales discretas ---
n = np.arange(0,30)
x_n = 0.9**n
h_n = (0.5**n) * (n >= 0)

plt.figure(figsize=(7,3))
# llamar a stem SIN el argumento 'use_line_collection'
plt.stem(n, x_n); plt.title("x[n]=0.9^n")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "x_discreta.png")); plt.close()

# convolución discreta
y_n = np.convolve(x_n, h_n)[:len(n)]
plt.figure(figsize=(7,3))
plt.stem(n, y_n); plt.title("y[n]=x[n]*h[n]")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "salida_discreta.png")); plt.close()

print("Listo. Imágenes guardadas en la carpeta 'outputs'.")