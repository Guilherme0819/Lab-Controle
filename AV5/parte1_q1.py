import numpy as np
import matplotlib.pyplot as plt
import control as ct
from scipy.optimize import minimize_scalar

# ==========================================
# 1. DEFINIÇÃO DA PLANTA G(s)
# ==========================================
# G(s) = (s + 5) / [(s - 1)(s + 3)(s^2 + 6s + 13)]
num = [1, 5]
den = np.polymul([1, -1], np.polymul([1, 3], [1, 6, 13]))
G = ct.tf(num, den)

print("="*60)
print(" PARTE 1 - QUESTÃO 1: ANÁLISE DE ESTABILIDADE E ROOT LOCUS")
print("="*60)
print("Planta G(s):")
print(G)

# ==========================================
# 2. ALÍNEA b) LIMITES DE ESTABILIDADE (Routh-Hurwitz / Numérico)
# ==========================================
# Equação característica: s^4 + 8s^3 + 22s^2 + (8+K)s + (5K - 39) = 0
# Limite inferior (polo na origem): 5K - 39 = 0 => K_min = 7.8
# Limite superior (cruzamento eixo imaginário): K^2 + 160K - 3840 = 0
K_min = 39.0 / 5.0
K_max = -80.0 + np.sqrt(80.0**2 + 3840.0)

print(f"\n[Alínea b] Faixa de Estabilidade (K > 0): {K_min:.4f} < K < {K_max:.4f}")

# ==========================================
# 3. ALÍNEA c) GANHO PARA AMORTECIMENTO CRÍTICO (zeta = 1)
# ==========================================
# Procuramos o K dentro da faixa estável onde os polos dominantes deixam de ser
# complexos conjugados e passam a ser reais iguais (ponto de separação/breakaway)
def max_imag_dominante(K_val):
    sys_cl = ct.feedback(K_val * G, 1)
    polos = ct.poles(sys_cl)
    # Ordena pelos polos mais próximos do eixo imaginário (dominantes)
    polos_ord = sorted(polos, key=lambda p: abs(np.real(p)))
    return abs(np.imag(polos_ord[0])) + abs(np.imag(polos_ord[1]))

# O amortecimento crítico ocorre na transição entre real e complexo (entre 8 e 10)
res = minimize_scalar(max_imag_dominante, bounds=(8.0, 9.5), method='bounded')
K_crit = res.x
polos_crit = ct.poles(ct.feedback(K_crit * G, 1))

print(f"\n[Alínea c] Ganho para Amortecimento Crítico: K_crit ≈ {K_crit:.4f}")
print("Polos em Malha Fechada (Crítico):", np.round(polos_crit, 4))

# ==========================================
# 4. ALÍNEA d) MÉTRICAS PARA K = 10, 14 e 18
# ==========================================
print("\n[Alínea d] Desempenho em Malha Fechada:")
print("-" * 60)
valores_K_d = [10, 14, 18]

for K_val in valores_K_d:
    sys_cl = ct.feedback(K_val * G, 1)
    polos = ct.poles(sys_cl)
    # Polos dominantes (os dois com maior parte real / mais próximos do eixo jw)
    polos_dom = sorted(polos, key=lambda p: np.real(p), reverse=True)[:2]
    wd = abs(np.imag(polos_dom[0]))
    
    # Métricas da resposta ao degrau (faixa de 2%)
    info = ct.step_info(sys_cl, SettlingTimeThreshold=0.02)
    y_final = info['SteadyStateValue']
    ess = abs(1.0 - y_final)
    overshoot = info['Overshoot']
    ts = info['SettlingTime']
    
    print(f"K = {K_val}:")
    print(f"  Polos Dominantes        : {polos_dom[0]:.4f}, {polos_dom[1]:.4f}")
    print(f"  Erro Regime (e_ss)      : {ess:.4f} ({ess*100:.2f}%)")
    print(f"  Overshoot (MP%)         : {overshoot:.2f}%")
    print(f"  Freq. Nat. Amort. (wd)  : {wd:.4f} rad/s")
    print(f"  Tempo Acomodação (ts 2%): {ts:.4f} s")
    print("-" * 60)

# ==========================================
# 5. GERAÇÃO DOS GRÁFICOS
# ==========================================

# GRÁFICO 1: Alínea a) Simulação para K = 4 (Instável)
t_inst = np.linspace(0, 6, 1000)
t_a, y_a = ct.step_response(ct.feedback(4 * G, 1), T=t_inst)
plt.figure(figsize=(9, 4.5))
plt.plot(t_a, y_a, 'r-', linewidth=2, label='Saída $y(t)$ para $K = 4$')
plt.title("Questão 1a - Resposta ao Degrau em Malha Fechada ($K = 4$ - Instável)")
plt.xlabel("Tempo (s)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# GRÁFICO 2: Alínea b) Lugar das Raízes (Root Locus)
plt.figure(figsize=(8, 6))
ct.root_locus_plot(G, grid=True)
plt.title("Questão 1b - Lugar das Raízes (Root Locus) de $G(s)$")
plt.tight_layout()
plt.show()

# GRÁFICO 3: Alínea b) Resposta nos Limites de Estabilidade (K_min e K_max)
t_lim = np.linspace(0, 20, 2000)
_, y_kmin = ct.step_response(ct.feedback(K_min * G, 1), T=t_lim)
_, y_kmax = ct.step_response(ct.feedback(K_max * G, 1), T=t_lim)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
ax1.plot(t_lim, y_kmin, 'b-', linewidth=2)
ax1.set_title(f"Limite Inferior ($K = {K_min:.2f}$ - Marginalmente Estável)")
ax1.set_xlabel("Tempo (s)")
ax1.set_ylabel("Amplitude")
ax1.grid(True)

ax2.plot(t_lim, y_kmax, 'm-', linewidth=2)
ax2.set_title(f"Limite Superior ($K = {K_max:.2f}$ - Oscilação Sustentada)")
ax2.set_xlabel("Tempo (s)")
ax2.set_ylabel("Amplitude")
ax2.grid(True)
plt.tight_layout()
plt.show()

# GRÁFICO 4: Alínea c) Resposta com Amortecimento Crítico
t_crit = np.linspace(0, 15, 1000)
_, y_crit = ct.step_response(ct.feedback(K_crit * G, 1), T=t_crit)
plt.figure(figsize=(9, 4.5))
plt.plot(t_crit, y_crit, 'g-', linewidth=2, label=f'Amortecimento Crítico ($K = {K_crit:.4f}$)')
plt.axhline(y_crit[-1], color='k', linestyle='--', alpha=0.6, label=f'Valor Final ({y_crit[-1]:.3f})')
plt.title("Questão 1c - Resposta ao Degrau com Amortecimento Crítico")
plt.xlabel("Tempo (s)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# GRÁFICO 5: Alínea d) Comparação para K = 10, 14 e 18
t_d = np.linspace(0, 15, 1500)
plt.figure(figsize=(10, 5))
for K_val, cor in zip(valores_K_d, ['b', 'orange', 'purple']):
    _, y_d = ct.step_response(ct.feedback(K_val * G, 1), T=t_d)
    plt.plot(t_d, y_d, color=cor, linewidth=2, label=f'$K = {K_val}$')

plt.title("Questão 1d - Comparação da Resposta ao Degrau para $K = 10, 14$ e $18$")
plt.xlabel("Tempo (s)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()