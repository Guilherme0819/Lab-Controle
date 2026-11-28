clear; clc; close all;
s = tf('s');

% (a) Planta e controlador para a = 12
a = 12;
G = 1/s^2;
C0 = (s+a)/(s+6);       % controlador sem o ganho K

figure;
rlocus(C0*G);
grid on;
title('Questao 2(a) - Lugar das raizes para a = 12');

% (b) Deslocamento do zero: s = -a
valores_a = [12 10 6 2/3 0.5];
for i = 1:length(valores_a)
    a = valores_a(i);
    C0 = (s+a)/(s+6);
    figure;
    rlocus(C0*G);
    grid on;
    title(['Lugar das raizes - a = ', num2str(a)]);
end

% Respostas ao degrau para a = 12
a = 12;
C0 = (s+a)/(s+6);
figure; hold on;
for K = [1 5 12]
    T = feedback(K*C0*G, 1);
    step(T);
end
grid on;
legend('K=1','K=5','K=12');
title('Resposta ao degrau - a = 12');
hold off;

% (c) Polo triplo: a = 2/3 e K = 12
a = 2/3; K = 12;
T = feedback(K*((s+a)/(s+6))*G, 1);
disp('Polos para a=2/3 e K=12:');
pole(T)

% (d1) Controlador base com zero em -10
C_base = (s+10)/(s+6);
figure; rlocus(C_base*G); grid on;
title('Controlador base - zero em -10');

% (d2) Adicionar zero em -2
C_zero = (s+10)*(s+2)/(s+6);
figure; rlocus(C_zero*G); grid on;
title('Controlador com zero adicional em -2');

% (d3) Remover zero adicional e adicionar polo em -2
C_polo = (s+10)/((s+6)*(s+2));
figure; rlocus(C_polo*G); grid on;
title('Controlador com polo adicional em -2');
