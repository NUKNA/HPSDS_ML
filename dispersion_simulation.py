import os
import numpy as np
import math
import matplotlib.pyplot as plt
import matplotlib as mpl
import data_preprocess as dp
import voigt_fit
import config

# 输入参数
T = 300                 #温度/K
P = 1                   #气体压力/atm
X = 0.01                #气体浓度，无量纲
L = 800                 #光程长度/cm
M = 17.026549           #气体的摩尔质量/(g/mol)
wavenum_start = 6611.7  #开始波数/(cm-1)
wavenum_stop = 6613.3   #结束波数/(cm-1)
d_wavenum = 0.0001       #波数间隔/(cm-1)
this_path = os.path.dirname(os.path.abspath(__file__))
Q, hitran, column = dp.load_hitran(this_path, this_path, 'NH3', wavenum_start)
print('[nu, sw, gamma_air, gamma_self, n_air, a, elower]')
print(column)
wavenum = np.arange(wavenum_start, wavenum_stop, d_wavenum)

ST = voigt_fit.st_unit_conversion(Q, T, config.T_0, config.c, config.h, hitran, config.k)
voigt_fit = voigt_fit.mclean_fit(Q, hitran, wavenum, T, M, P)

mpl.rcParams['font.family'] = 'Times New Roman'
plt.figure(figsize=[8,6])
plt.scatter(ST[:,0],ST[:,1])
plt.xlabel('Wavenum/(cm-1)')
plt.ylabel('S(T)')
plt.show()

# Transmission`
alpha_nu = voigt_fit*P*X
plt.figure(figsize=[8,6])
plt.plot(wavenum, alpha_nu)
plt.xlabel('Wavenum/(cm-1)')
plt.ylabel('Absorbance')
plt.show()

# K-K relationship
integral = np.zeros(wavenum.shape[0], dtype=float)
for k in range(wavenum.shape[0]):
    if k%1000 == 0:
        print(f'Calculating integral of K-K relationship: {k}/{wavenum.shape[0]}')
        # plt.plot(wavenum, integral)
        # plt.show()
    for i in range(wavenum.shape[0]):
        if wavenum[k]!=wavenum[i]:
            integral[i] = integral[i] + alpha_nu[k] / (2 * math.pi * config.c * (wavenum[k] ** 2 - wavenum[i] ** 2)) * d_wavenum
        else:
            integral[i] = integral[i] + 0

n_nu = 1 + config.c/math.pi * integral
plt.figure(figsize=[8,6])
plt.plot(wavenum, n_nu)
plt.xlabel('Wavenum/(cm-1)')
plt.ylabel('n(ν)')
plt.show()

plt.figure(figsize=[8,6])
plt.plot(wavenum, alpha_nu)
plt.plot(wavenum, (n_nu-1)*1e5)
plt.plot(wavenum, np.zeros(wavenum.shape[0]), linestyle='--')
plt.xlabel('Wavenum/(cm-1)')
plt.show()

print('End of the program.')