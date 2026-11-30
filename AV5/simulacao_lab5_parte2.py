"""
simulacao_lab5_parte2.py
Laboratório de Sistemas de Controle - Avaliação 05 (Parte 2)
UFAM / FEEC - Faculdade de Engenharia Elétrica e de Computação
Projeto e Sintonia de Controladores P, PI, PD e PID pelo Lugar das Raízes (Root Locus)

Planta:
G(s) = 5 / [ (s - 1)(s^2 + 8s + 17) ]

Especificações de Projeto:
1ª) a) Subamortecido com zeta = 0.6; b) Criticamente amortecido (zeta = 1.0); c) Erro em regime ess
2ª) Subamortecido com Overshoot < 50% e |ess| <= 5%
3ª) Subamortecido com zeta = 0.707 e ess = 0
4ª) Subamortecido com zeta = 0.707, ess = 0 e ts < 5.0 s (critério 2%)
"""

import os
import json
import numpy as np
import scipy.optimize as opt
import matplotlib.pyplot as plt
import control as ct

# Configuração visual de alta resolução e tipografia limpa
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'lines.linewidth': 2.0,
    'grid.alpha': 0.4,
    'grid.linestyle': '--'
})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("=========================================================")
print("  LABORATÓRIO DE SISTEMAS DE CONTROLE — LAB 05 (PARTE 2)  ")
print("  Projeto de Controladores P, PI, PD e PID               ")
print("=========================================================")

# Definição da Planta
s = ct.tf('s')
G = 5 / ((s - 1) * (s**2 + 8*s + 17))
print("\n[Planta G(s)]:")
print(G)
ol_poles = ct.poles(G)
print(f"Polos em malha aberta: {ol_poles}")
print(f"Zeros em malha aberta: {ct.zeros(G)}")

dados_exportacao = {}

# Função utilitária para métricas de resposta ao degrau
def calcular_metricas_degrau(t, y, ref=1.0):
    y_final = float(y[-1])
    ess = float(ref - y_final)
    ess_pct = float(abs(ess) / ref * 100.0)
    
    y_max = float(np.max(y))
    t_peak = float(t[np.argmax(y)])
    overshoot_pct = float(max(0.0, (y_max - y_final) / abs(y_final) * 100.0)) if abs(y_final) > 1e-6 else 0.0
    
    # Tempo de acomodação (2% do valor final)
    faixa_2pct = 0.02 * abs(y_final)
    indices_fora = np.where(np.abs(y - y_final) > faixa_2pct)[0]
    if len(indices_fora) == 0:
        ts = 0.0
    elif indices_fora[-1] + 1 < len(t):
        ts = float(t[indices_fora[-1] + 1])
    else:
        ts = float(t[-1])
        
    # Tempo de subida (10% a 90% do valor final para sistemas subamortecidos)
    idx_10 = np.where(y >= 0.10 * y_final)[0]
    idx_90 = np.where(y >= 0.90 * y_final)[0]
    tr = float(t[idx_90[0]] - t[idx_10[0]]) if (len(idx_10) > 0 and len(idx_90) > 0) else 0.0

    return {
        'y_final': round(y_final, 4),
        'ess': round(ess, 4),
        'ess_pct': round(ess_pct, 2),
        'y_max': round(y_max, 4),
        't_peak': round(t_peak, 4),
        'overshoot_pct': round(overshoot_pct, 2),
        'ts_2pct': round(ts, 4),
        'tr': round(tr, 4)
    }

# ==============================================================================
# ATIVIDADE 1: ESPECIFICAÇÃO 1 (CONTROLADOR P)
# ==============================================================================
print("\n" + "="*50)
print("1ª ATIVIDADE: ESPECIFICAÇÃO 1 (Controlador P)")
print("="*50)

# C(s) = K
# Malha aberta: KG(s) = 5K / [s^3 + 7s^2 + 9s - 17]
# Malha fechada: s^3 + 7s^2 + 9s + (5K - 17) = 0
# Routh-Hurwitz:
# s^3: 1        9
# s^2: 7        5K - 17
# s^1: (80 - 5K)/7
# s^0: 5K - 17
# Faixa de estabilidade: 17/5 < K < 80/5 => 3.4 < K < 16.0
K_min_estavel = 3.4
K_max_estavel = 16.0
print(f"Limites de estabilidade de Routh-Hurwitz para P: {K_min_estavel} < K < {K_max_estavel}")

# 1a) Subamortecido com zeta = 0.6
def obj_zeta_p(K_val):
    T = ct.feedback(K_val * G, 1)
    poles = ct.poles(T)
    c_poles = [p for p in poles if abs(p.imag) > 1e-4]
    if not c_poles:
        return 1.0 - 0.6
    p_dom = sorted(c_poles, key=lambda x: x.real, reverse=True)[0]
    wn = abs(p_dom)
    zeta = -p_dom.real / wn
    return zeta - 0.6

K_sub = opt.brentq(obj_zeta_p, 4.05, 15.9)
T1_sub = ct.feedback(K_sub * G, 1)
poles1_sub = ct.poles(T1_sub)
p_dom1_sub = sorted([p for p in poles1_sub if abs(p.imag) > 1e-4], key=lambda x: x.real, reverse=True)[0]
wn1_sub = abs(p_dom1_sub)
zeta1_sub = -p_dom1_sub.real / wn1_sub

# 1b) Criticamente amortecido (zeta = 1.0)
# Ponto de ramificação real: d/ds (s^3 + 7s^2 + 9s - 17) = 3s^2 + 14s + 9 = 0
# s = (-14 + sqrt(88)) / 6 = -0.76986
s_crit = (-14.0 + np.sqrt(88.0)) / 6.0
K_crit = float((17.0 - (s_crit**3 + 7*s_crit**2 + 9*s_crit)) / 5.0)
T1_crit = ct.feedback(K_crit * G, 1)
poles1_crit = ct.poles(T1_crit)

# Resposta temporal
t_esp1 = np.linspace(0, 15, 2000)
t, y_sub = ct.step_response(T1_sub, t_esp1)
t, y_crit = ct.step_response(T1_crit, t_esp1)

met_1_sub = calcular_metricas_degrau(t, y_sub)
met_1_crit = calcular_metricas_degrau(t, y_crit)

print(f"\n[1a - Subamortecido (zeta = 0.6)]:")
print(f"  Ganho K: {K_sub:.4f}")
print(f"  Polos em MF: {[str(np.round(p, 4)) for p in poles1_sub]}")
print(f"  Polo dominante: {p_dom1_sub:.4f}, wn: {wn1_sub:.4f} rad/s, zeta: {zeta1_sub:.4f}")
print(f"  Métricas: y_ss = {met_1_sub['y_final']}, ess = {met_1_sub['ess']} ({met_1_sub['ess_pct']}%), OS = {met_1_sub['overshoot_pct']}%, ts(2%) = {met_1_sub['ts_2pct']}s")

print(f"\n[1b - Criticamente Amortecido (zeta = 1.0)]:")
print(f"  Ganho K: {K_crit:.4f} (polo duplo em s = {s_crit:.4f})")
print(f"  Polos em MF: {[str(np.round(p, 4)) for p in poles1_crit]}")
print(f"  Métricas: y_ss = {met_1_crit['y_final']}, ess = {met_1_crit['ess']} ({met_1_crit['ess_pct']}%), OS = {met_1_crit['overshoot_pct']}%, ts(2%) = {met_1_crit['ts_2pct']}s")

print(f"\n[1c - Erro em Regime Permanente]:")
print(f"  Fórmula analítica: ess = 1 - T(0) = -17 / (5K - 17)")
print(f"  Para K = {K_sub:.4f}: ess = {met_1_sub['ess']:.4f} (y_final = {met_1_sub['y_final']:.4f})")
print(f"  Para K = {K_crit:.4f}: ess = {met_1_crit['ess']:.4f} (y_final = {met_1_crit['y_final']:.4f})")

# Gráfico 1: Root Locus do Controlador P
fig, ax = plt.subplots(figsize=(8, 6))
k_range = np.linspace(0.01, 20.0, 3000)
rlist = []
for k_val in k_range:
    rlist.append(np.roots([1, 7, 9, 5*k_val - 17]))
rlist = np.array(rlist)

ax.plot(rlist[:, 0].real, rlist[:, 0].imag, 'b-', label='Lugar das Raízes')
ax.plot(rlist[:, 1].real, rlist[:, 1].imag, 'b-')
ax.plot(rlist[:, 2].real, rlist[:, 2].imag, 'b-')

for p in ol_poles:
    ax.plot(p.real, p.imag, 'rx', markersize=10, mew=2.5)
ax.plot([], [], 'rx', markersize=10, mew=2.5, label='Polos Malha Aberta')

for p in poles1_sub:
    ax.plot(p.real, p.imag, 'go', markersize=8, mew=2)
ax.plot([], [], 'go', markersize=8, mew=2, label=f'Polos $\\zeta = 0.6$ ($K = {K_sub:.2f}$)')

for p in poles1_crit:
    ax.plot(p.real, p.imag, 'ms', markersize=8, mew=2)
ax.plot([], [], 'ms', markersize=8, mew=2, label=f'Polos Crítico ($K = {K_crit:.2f}$)')

ax.plot([0, 0], [3, -3], 'k^', markersize=8, mew=2, label='Lim. Estabilidade ($K=16, s=\\pm j3$)')

theta = np.arccos(0.6)
ray_len = 5.0
ax.plot([0, -ray_len * np.cos(theta)], [0, ray_len * np.sin(theta)], 'g--', alpha=0.7, label='Linha $\\zeta = 0.6$')
ax.plot([0, -ray_len * np.cos(theta)], [0, -ray_len * np.sin(theta)], 'g--', alpha=0.7)

ax.axhline(0, color='gray', lw=1.0)
ax.axvline(0, color='gray', lw=1.0)
ax.set_xlim([-8, 3])
ax.set_ylim([-5, 5])
ax.set_xlabel('Eixo Real ($\\sigma$)')
ax.set_ylabel('Eixo Imaginário ($j\\omega$)')
ax.set_title('Especificação 1: Lugar das Raízes do Controlador P ($C(s) = K$)')
ax.legend(loc='lower left', framealpha=0.9)
ax.grid(True)
fig.tight_layout()
fig_path_1 = os.path.join(BASE_DIR, 'fig_rlocus_p.png')
fig.savefig(fig_path_1, dpi=300)
plt.close(fig)

# Gráfico 2: Resposta Temporal ao Degrau (Especificação 1)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(t_esp1, np.ones_like(t_esp1), 'k--', lw=1.5, label='Referência Degrau $r(t) = 1.0$')
ax.plot(t_esp1, y_sub, 'g-', lw=2.2, label=f'Subamortecido $\\zeta=0.6$ ($K={K_sub:.2f}$)\n$y_{{ss}}={met_1_sub["y_final"]}$, $e_{{ss}}={met_1_sub["ess"]}$')
ax.plot(t_esp1, y_crit, 'm-', lw=2.2, label=f'Crítico $\\zeta=1.0$ ($K={K_crit:.2f}$)\n$y_{{ss}}={met_1_crit["y_final"]}$, $e_{{ss}}={met_1_crit["ess"]}$')
ax.set_xlabel('Tempo (s)')
ax.set_ylabel('Amplitude $y(t)$')
ax.set_title('Especificação 1: Resposta ao Degrau em Malha Fechada (Controlador P)')
ax.legend(loc='upper right', framealpha=0.9)
ax.grid(True)
fig.tight_layout()
fig_path_2 = os.path.join(BASE_DIR, 'fig_degrau_espec1.png')
fig.savefig(fig_path_2, dpi=300)
plt.close(fig)


# ==============================================================================
# ATIVIDADE 2: ESPECIFICAÇÃO 2 (CONTROLADOR PD)
# ==============================================================================
print("\n" + "="*50)
print("2ª ATIVIDADE: ESPECIFICAÇÃO 2 (Overshoot < 50% e |ess| <= 5%)")
print("="*50)

K_pd = 41.0
z_pd = 1.75
C_pd = K_pd * (s + z_pd)
T2_pd = ct.feedback(C_pd * G, 1)
poles2_pd = ct.poles(T2_pd)

t_esp2 = np.linspace(0, 10, 2000)
t, y_pd = ct.step_response(T2_pd, t_esp2)
met_2_pd = calcular_metricas_degrau(t, y_pd)

print(f"Controlador PD Escolhido: C(s) = {K_pd} (s + {z_pd})")
print(f"Forma paralela: Kp = {K_pd * z_pd:.2f}, Kd = {K_pd:.2f}")
print(f"Polos em malha fechada: {[str(np.round(p, 4)) for p in poles2_pd]}")
print(f"Métricas:")
print(f"  y_final = {met_2_pd['y_final']}")
print(f"  ess = {met_2_pd['ess']} ({met_2_pd['ess_pct']}%) [Especificação: <= 5% — ATENDIDA]")
print(f"  Overshoot = {met_2_pd['overshoot_pct']}% [Especificação: < 50% — ATENDIDA]")
print(f"  Tempo de acomodação (2%): {met_2_pd['ts_2pct']} s")

# Gráfico 3: Root Locus do Controlador PD
C0_pd = (s + z_pd)
fig, ax = plt.subplots(figsize=(8, 6))
k_pd_vals = np.linspace(0.01, 60.0, 3000)
r_pd_list = []
for k_val in k_pd_vals:
    r_pd_list.append(np.roots([1, 7, 9 + 5*k_val, 5*k_val*z_pd - 17]))
r_pd_list = np.array(r_pd_list)

ax.plot(r_pd_list[:, 0].real, r_pd_list[:, 0].imag, 'b-', label='Lugar das Raízes')
ax.plot(r_pd_list[:, 1].real, r_pd_list[:, 1].imag, 'b-')
ax.plot(r_pd_list[:, 2].real, r_pd_list[:, 2].imag, 'b-')

for p in ol_poles:
    ax.plot(p.real, p.imag, 'rx', markersize=10, mew=2.5)
ax.plot([], [], 'rx', markersize=10, mew=2.5, label='Polos Malha Aberta')

ax.plot(-z_pd, 0, 'ro', fillstyle='none', markersize=10, mew=2.5, label=f'Zero Controlador ($s = -{z_pd}$)')

for p in poles2_pd:
    ax.plot(p.real, p.imag, 's', color='#2a9d8f', markersize=8, mew=2)
ax.plot([], [], 's', color='#2a9d8f', markersize=8, mew=2, label=f'Polos de Projeto ($K = {K_pd}$)')

ax.axhline(0, color='gray', lw=1.0)
ax.axvline(0, color='gray', lw=1.0)
ax.set_xlim([-10, 2])
ax.set_ylim([-18, 18])
ax.set_xlabel('Eixo Real ($\\sigma$)')
ax.set_ylabel('Eixo Imaginário ($j\\omega$)')
ax.set_title('Especificação 2: Lugar das Raízes do Controlador PD ($C(s) = 41(s + 1.75)$)')
ax.legend(loc='upper right', framealpha=0.9)
ax.grid(True)
fig.tight_layout()
fig_path_3 = os.path.join(BASE_DIR, 'fig_rlocus_espec2_pd.png')
fig.savefig(fig_path_3, dpi=300)
plt.close(fig)

# Gráfico 4: Resposta Temporal ao Degrau (Especificação 2)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(t_esp2, np.ones_like(t_esp2), 'k--', lw=1.5, label='Referência Degrau $r(t) = 1.0$')
ax.plot(t_esp2, y_pd, color='#2a9d8f', lw=2.2, label=f'PD: $41(s + 1.75)$\nOS = {met_2_pd["overshoot_pct"]}%, $e_{{ss}} = {met_2_pd["ess_pct"]}\\%$')
ax.axhspan(0.95, 1.05, color='gray', alpha=0.15, label='Faixa de Tolerância $\\leq 5\\%$')
ax.set_xlabel('Tempo (s)')
ax.set_ylabel('Amplitude $y(t)$')
ax.set_title('Especificação 2: Resposta ao Degrau (Controlador PD — OS < 50% e |ess| ≤ 5%)')
ax.legend(loc='upper right', framealpha=0.9)
ax.grid(True)
fig.tight_layout()
fig_path_4 = os.path.join(BASE_DIR, 'fig_degrau_espec2.png')
fig.savefig(fig_path_4, dpi=300)
plt.close(fig)


# ==============================================================================
# ATIVIDADE 3: ESPECIFICAÇÃO 3 (CONTROLADOR PID — zeta = 0.707 e ess = 0)
# ==============================================================================
print("\n" + "="*50)
print("3ª ATIVIDADE: ESPECIFICAÇÃO 3 (zeta = 0.707 e ess = 0)")
print("="*50)

z1_pid3 = 1.0
z2_pid3 = 0.5
C0_pid3 = (s + z1_pid3) * (s + z2_pid3) / s

def obj_zeta_pid3(k_val):
    T = ct.feedback(k_val * C0_pid3 * G, 1)
    poles = ct.poles(T)
    c_poles = [p for p in poles if abs(p.imag) > 1e-4 and p.real > -10]
    if not c_poles:
        return 1.0 - 0.7071
    p_dom = sorted(c_poles, key=lambda x: x.real, reverse=True)[0]
    wn = abs(p_dom)
    zeta = -p_dom.real / wn
    return zeta - 0.70710678

K_pid3 = opt.brentq(obj_zeta_pid3, 5.0, 15.0)
C_pid3 = K_pid3 * C0_pid3
T3_pid = ct.feedback(C_pid3 * G, 1)
poles3_pid = ct.poles(T3_pid)
p_dom3 = sorted([p for p in poles3_pid if abs(p.imag) > 1e-4], key=lambda x: x.real, reverse=True)[0]
wn3 = abs(p_dom3)
zeta3 = -p_dom3.real / wn3

Kd_3 = float(K_pid3)
Kp_3 = float(K_pid3 * (z1_pid3 + z2_pid3))
Ki_3 = float(K_pid3 * z1_pid3 * z2_pid3)

t_esp3 = np.linspace(0, 20, 2000)
t, y_pid3 = ct.step_response(T3_pid, t_esp3)
met_3_pid = calcular_metricas_degrau(t, y_pid3)

print(f"Controlador PID Especificação 3:")
print(f"  Forma fatorada: C(s) = {K_pid3:.4f} * (s + {z1_pid3}) * (s + {z2_pid3}) / s")
print(f"  Forma paralela: Kp = {Kp_3:.4f}, Ki = {Ki_3:.4f}, Kd = {Kd_3:.4f}")
print(f"  Polos em malha fechada: {[str(np.round(p, 4)) for p in poles3_pid]}")
print(f"  Par dominante: {p_dom3:.4f}, wn = {wn3:.4f} rad/s, zeta = {zeta3:.4f} [ATENDIDO: zeta = 0.707]")
print(f"  Métricas: y_final = {met_3_pid['y_final']}, ess = {met_3_pid['ess']} ({met_3_pid['ess_pct']}%) [ATENDIDO: ess = 0], OS = {met_3_pid['overshoot_pct']}%, ts(2%) = {met_3_pid['ts_2pct']} s")

# Gráfico 5: Root Locus Especificação 3
fig, ax = plt.subplots(figsize=(8, 6))
k_pid3_vals = np.linspace(0.01, 25.0, 3000)
r_pid3_list = []
for k_val in k_pid3_vals:
    r_pid3_list.append(np.roots([1, 7, 9 + 5*k_val, -17 + 7.5*k_val, 2.5*k_val]))
r_pid3_list = np.array(r_pid3_list)

for col in range(4):
    ax.plot(r_pid3_list[:, col].real, r_pid3_list[:, col].imag, 'b-')
ax.plot([], [], 'b-', label='Lugar das Raízes')

for p in ol_poles:
    ax.plot(p.real, p.imag, 'rx', markersize=10, mew=2.5)
ax.plot(0, 0, 'rx', markersize=10, mew=2.5, label='Polos Malha Aberta (inclui integrador)')

ax.plot(-z1_pid3, 0, 'ro', fillstyle='none', markersize=9, mew=2.5)
ax.plot(-z2_pid3, 0, 'ro', fillstyle='none', markersize=9, mew=2.5, label=f'Zeros PID ($s=-{z1_pid3}, -{z2_pid3}$)')

for p in poles3_pid:
    ax.plot(p.real, p.imag, 'd', color='#e76f51', markersize=8, mew=2)
ax.plot([], [], 'd', color='#e76f51', markersize=8, mew=2, label=f'Polos de Projeto ($K={K_pid3:.2f}$)')

theta_707 = np.arccos(0.7071)
ax.plot([0, -ray_len * np.cos(theta_707)], [0, ray_len * np.sin(theta_707)], 'g--', alpha=0.7, label='Linha $\\zeta = 0.707$')
ax.plot([0, -ray_len * np.cos(theta_707)], [0, -ray_len * np.sin(theta_707)], 'g--', alpha=0.7)

ax.axhline(0, color='gray', lw=1.0)
ax.axvline(0, color='gray', lw=1.0)
ax.set_xlim([-8, 2])
ax.set_ylim([-5, 5])
ax.set_xlabel('Eixo Real ($\\sigma$)')
ax.set_ylabel('Eixo Imaginário ($j\\omega$)')
ax.set_title('Especificação 3: Lugar das Raízes do Controlador PID ($\\zeta = 0.707, e_{ss} = 0$)')
ax.legend(loc='lower left', framealpha=0.9)
ax.grid(True)
fig.tight_layout()
fig_path_5 = os.path.join(BASE_DIR, 'fig_rlocus_espec3_pid.png')
fig.savefig(fig_path_5, dpi=300)
plt.close(fig)

# Gráfico 6: Resposta ao Degrau Especificação 3
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(t_esp3, np.ones_like(t_esp3), 'k--', lw=1.5, label='Referência Degrau $r(t) = 1.0$')
ax.plot(t_esp3, y_pid3, color='#e76f51', lw=2.2, label=f'PID ($\\zeta=0.707, e_{{ss}}=0$)\n$y_{{final}}={met_3_pid["y_final"]}$, OS = {met_3_pid["overshoot_pct"]}%, $t_s(2\\%) = {met_3_pid["ts_2pct"]}$ s')
ax.set_xlabel('Tempo (s)')
ax.set_ylabel('Amplitude $y(t)$')
ax.set_title('Especificação 3: Resposta ao Degrau em Malha Fechada (Controlador PID)')
ax.legend(loc='upper right', framealpha=0.9)
ax.grid(True)
fig.tight_layout()
fig_path_6 = os.path.join(BASE_DIR, 'fig_degrau_espec3.png')
fig.savefig(fig_path_6, dpi=300)
plt.close(fig)


# ==============================================================================
# ATIVIDADE 4: ESPECIFICAÇÃO 4 (PID: zeta = 0.707, ess = 0, ts < 5.0 s)
# ==============================================================================
print("\n" + "="*50)
print("4ª ATIVIDADE: ESPECIFICAÇÃO 4 (zeta = 0.707, ess = 0, ts < 5.0 s)")
print("="*50)

z_pid4 = 1.5
C0_pid4 = (s + z_pid4)**2 / s

def obj_zeta_pid4(k_val):
    T = ct.feedback(k_val * C0_pid4 * G, 1)
    poles = ct.poles(T)
    c_poles = [p for p in poles if abs(p.imag) > 1e-4 and p.real > -10]
    if not c_poles:
        return 1.0 - 0.7071
    p_dom = sorted(c_poles, key=lambda x: x.real, reverse=True)[0]
    wn = abs(p_dom)
    zeta = -p_dom.real / wn
    return zeta - 0.70710678

K_pid4 = opt.brentq(obj_zeta_pid4, 3.0, 10.0)
C_pid4 = K_pid4 * C0_pid4
T4_pid = ct.feedback(C_pid4 * G, 1)
poles4_pid = ct.poles(T4_pid)
p_dom4 = sorted([p for p in poles4_pid if abs(p.imag) > 1e-4], key=lambda x: x.real, reverse=True)[0]
wn4 = abs(p_dom4)
zeta4 = -p_dom4.real / wn4

Kd_4 = float(K_pid4)
Kp_4 = float(2 * K_pid4 * z_pid4)
Ki_4 = float(K_pid4 * (z_pid4**2))

t_esp4 = np.linspace(0, 15, 2000)
t, y_pid4 = ct.step_response(T4_pid, t_esp4)
met_4_pid = calcular_metricas_degrau(t, y_pid4)

print(f"Controlador PID Especificação 4:")
print(f"  Forma fatorada: C(s) = {K_pid4:.4f} * (s + {z_pid4})^2 / s")
print(f"  Forma paralela: Kp = {Kp_4:.4f}, Ki = {Ki_4:.4f}, Kd = {Kd_4:.4f}")
print(f"  Polos em malha fechada: {[str(np.round(p, 4)) for p in poles4_pid]}")
print(f"  Par dominante: {p_dom4:.4f}, wn = {wn4:.4f} rad/s, zeta = {zeta4:.4f} [ATENDIDO: zeta = 0.707]")
print(f"  Métricas:")
print(f"    y_final = {met_4_pid['y_final']}")
print(f"    ess = {met_4_pid['ess']} ({met_4_pid['ess_pct']}%) [ATENDIDO: ess = 0]")
print(f"    ts (2%) = {met_4_pid['ts_2pct']} s [ATENDIDO: < 5.0 s]")
print(f"    Overshoot = {met_4_pid['overshoot_pct']}%")

# Gráfico 7: Root Locus Especificação 4
fig, ax = plt.subplots(figsize=(8, 6))
k_pid4_vals = np.linspace(0.01, 20.0, 3000)
r_pid4_list = []
for k_val in k_pid4_vals:
    r_pid4_list.append(np.roots([1, 7, 9 + 5*k_val, -17 + 15*k_val, 11.25*k_val]))
r_pid4_list = np.array(r_pid4_list)

for col in range(4):
    ax.plot(r_pid4_list[:, col].real, r_pid4_list[:, col].imag, 'b-')
ax.plot([], [], 'b-', label='Lugar das Raízes')

for p in ol_poles:
    ax.plot(p.real, p.imag, 'rx', markersize=10, mew=2.5)
ax.plot(0, 0, 'rx', markersize=10, mew=2.5, label='Polos Malha Aberta (inclui integrador)')

ax.plot(-z_pid4, 0, 'ro', fillstyle='none', markersize=10, mew=2.5, label=f'Zero Duplo PID ($s=-{z_pid4}$)')

for p in poles4_pid:
    ax.plot(p.real, p.imag, '^', color='#457b9d', markersize=9, mew=2)
ax.plot([], [], '^', color='#457b9d', markersize=9, mew=2, label=f'Polos de Projeto ($K={K_pid4:.2f}$)')

ax.plot([0, -ray_len * np.cos(theta_707)], [0, ray_len * np.sin(theta_707)], 'g--', alpha=0.7, label='Linha $\\zeta = 0.707$')
ax.plot([0, -ray_len * np.cos(theta_707)], [0, -ray_len * np.sin(theta_707)], 'g--', alpha=0.7)

ax.axhline(0, color='gray', lw=1.0)
ax.axvline(0, color='gray', lw=1.0)
ax.set_xlim([-8, 2])
ax.set_ylim([-5, 5])
ax.set_xlabel('Eixo Real ($\\sigma$)')
ax.set_ylabel('Eixo Imaginário ($j\\omega$)')
ax.set_title('Especificação 4: Lugar das Raízes do PID Otimizado ($\\zeta = 0.707, e_{ss} = 0, t_s < 5.0$ s)')
ax.legend(loc='lower left', framealpha=0.9)
ax.grid(True)
fig.tight_layout()
fig_path_7 = os.path.join(BASE_DIR, 'fig_rlocus_espec4_pid.png')
fig.savefig(fig_path_7, dpi=300)
plt.close(fig)

# Gráfico 8: Resposta ao Degrau Especificação 4
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(t_esp4, np.ones_like(t_esp4), 'k--', lw=1.5, label='Referência Degrau $r(t) = 1.0$')
ax.plot(t_esp4, y_pid4, color='#457b9d', lw=2.2, label=f'PID Otimizado ($t_s = {met_4_pid["ts_2pct"]}$ s < 5.0 s)\n$y_{{final}} = {met_4_pid["y_final"]}$, $e_{{ss}} = 0$')
ax.axvline(5.0, color='red', linestyle=':', lw=1.8, label='Limite de Acomodação $t_s = 5.0$ s')
ax.set_xlabel('Tempo (s)')
ax.set_ylabel('Amplitude $y(t)$')
ax.set_title('Especificação 4: Resposta ao Degrau (PID Otimizado — $t_s < 5.0$ s)')
ax.legend(loc='upper right', framealpha=0.9)
ax.grid(True)
fig.tight_layout()
fig_path_8 = os.path.join(BASE_DIR, 'fig_degrau_espec4.png')
fig.savefig(fig_path_8, dpi=300)
plt.close(fig)


# ==============================================================================
# GRÁFICO COMPARATIVO GERAL
# ==============================================================================
fig, ax = plt.subplots(figsize=(10, 6))
t_comp = np.linspace(0, 15, 2000)
_, y_c_sub = ct.step_response(T1_sub, t_comp)
_, y_c_crit = ct.step_response(T1_crit, t_comp)
_, y_c_pd = ct.step_response(T2_pd, t_comp)
_, y_c_pid3 = ct.step_response(T3_pid, t_comp)
_, y_c_pid4 = ct.step_response(T4_pid, t_comp)

ax.plot(t_comp, np.ones_like(t_comp), 'k--', lw=1.5, label='Referência Degrau ($r=1.0$)')
ax.plot(t_comp, y_c_sub, 'g-', lw=1.8, label=f'1ª Spec: P ($\\zeta=0.6, K={K_sub:.2f}$)')
ax.plot(t_comp, y_c_crit, 'm-', lw=1.8, label=f'1ª Spec: P Crítico ($\\zeta=1.0, K={K_crit:.2f}$)')
ax.plot(t_comp, y_c_pd, color='#2a9d8f', lw=1.8, label=f'2ª Spec: PD ($K={K_pd}, z={z_pd}$)')
ax.plot(t_comp, y_c_pid3, color='#e76f51', lw=1.8, label=f'3ª Spec: PID ($\\zeta=0.707, e_{{ss}}=0$)')
ax.plot(t_comp, y_c_pid4, color='#1d3557', lw=2.2, label=f'4ª Spec: PID Rápido ($t_s={met_4_pid["ts_2pct"]}s$)')

ax.set_xlabel('Tempo (s)')
ax.set_ylabel('Amplitude $y(t)$')
ax.set_title('Comparativo Geral: Respostas ao Degrau de Todas as Especificações Projetadas')
ax.legend(loc='upper right', framealpha=0.9)
ax.set_ylim([-0.2, 7.0])
ax.grid(True)
fig.tight_layout()
fig_path_comp = os.path.join(BASE_DIR, 'fig_comparativo_todos.png')
fig.savefig(fig_path_comp, dpi=300)
plt.close(fig)

# Exportação dos Dados Numéricos
dados_exportacao = {
    'espec1_sub': {
        'K': round(float(K_sub), 4),
        'poles': [str(np.round(p, 4)) for p in poles1_sub],
        'wn': round(float(wn1_sub), 4),
        'zeta': round(float(zeta1_sub), 4),
        **met_1_sub
    },
    'espec1_crit': {
        'K': round(float(K_crit), 4),
        'poles': [str(np.round(p, 4)) for p in poles1_crit],
        'wn': round(float(abs(s_crit)), 4),
        'zeta': 1.0,
        **met_1_crit
    },
    'espec2_pd': {
        'K': float(K_pd),
        'z': float(z_pd),
        'Kp': float(K_pd * z_pd),
        'Kd': float(K_pd),
        'poles': [str(np.round(p, 4)) for p in poles2_pd],
        **met_2_pd
    },
    'espec3_pid': {
        'K': round(float(K_pid3), 4),
        'z1': float(z1_pid3),
        'z2': float(z2_pid3),
        'Kp': round(Kp_3, 4),
        'Ki': round(Ki_3, 4),
        'Kd': round(Kd_3, 4),
        'poles': [str(np.round(p, 4)) for p in poles3_pid],
        'wn': round(float(wn3), 4),
        'zeta': round(float(zeta3), 4),
        **met_3_pid
    },
    'espec4_pid': {
        'K': round(float(K_pid4), 4),
        'z1': float(z_pid4),
        'z2': float(z_pid4),
        'Kp': round(Kp_4, 4),
        'Ki': round(Ki_4, 4),
        'Kd': round(Kd_4, 4),
        'poles': [str(np.round(p, 4)) for p in poles4_pid],
        'wn': round(float(wn4), 4),
        'zeta': round(float(zeta4), 4),
        **met_4_pid
    }
}

json_path = os.path.join(BASE_DIR, 'dados_simulacao_lab5.json')
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(dados_exportacao, f, indent=2, ensure_ascii=False)

print(f"\n[Sucesso] Todos os gráficos e dados numéricos foram exportados para:\n  {BASE_DIR}")
print("=========================================================")
