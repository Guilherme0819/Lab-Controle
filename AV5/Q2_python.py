import numpy as np
import matplotlib.pyplot as plt
import control as ct

s = ct.TransferFunction.s

def lugar_raizes(a, titulo):
    L = (s + a) / (s**2 * (s + 6))
    plt.figure()
    ct.root_locus_plot(L, gains=np.logspace(-3, 3, 1500), grid=True)
    plt.title(titulo)
    plt.xlabel('Parte real')
    plt.ylabel('Parte imaginária')
    plt.axis('equal')
    plt.show()

# (a) Caso inicial
lugar_raizes(12, 'Root locus - a = 12')

# (b) Comparação ao deslocar o zero
for a in [10, 6, 2/3, 0.5]:
    lugar_raizes(a, f'Root locus - a = {a:g}')

# Resposta ao degrau para a = 12 e alguns ganhos
for K in [1, 5, 12]:
    L = K * (s + 12) / (s**2 * (s + 6))
    T = ct.feedback(L, 1)
    t, y = ct.step_response(T)
    plt.plot(t, y, label=f'K = {K}')
plt.title('Resposta ao degrau - a = 12')
plt.xlabel('Tempo (s)')
plt.ylabel('Saída')
plt.grid(True)
plt.legend()
plt.show()

# (d) Controlador base, zero adicional e polo adicional
L_base = (s + 10) / (s**2 * (s + 6))
L_zero = (s + 10) * (s + 2) / (s**2 * (s + 6))
L_polo = (s + 10) / (s**2 * (s + 6) * (s + 2))

for L, titulo in [
    (L_base, 'Base: zero em -10'),
    (L_zero, 'Zero adicional em -2'),
    (L_polo, 'Polo adicional em -2')
]:
    plt.figure()
    ct.root_locus_plot(L, gains=np.logspace(-3, 3, 1500), grid=True)
    plt.title(titulo)
    plt.xlabel('Parte real')
    plt.ylabel('Parte imaginária')
    plt.axis('equal')
    plt.show()

# (c) Conferência do polo triplo
polos = np.roots([1, 6, 12, 8])  # a=2/3, K=12
print('Polos para a=2/3 e K=12:', polos)