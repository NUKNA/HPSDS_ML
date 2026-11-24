import os
import numpy as np
import math
import matplotlib.pyplot as plt
import matplotlib as mpl
import data_preprocess as dp
import config

def dispersion_simulation(
        gas_name: str,
        T: float|int,
        P: float|int,
        X: float|int,
        L: float|int,
        M: float|int,
        wavenum_start: float|int,
        wavenum_stop: float|int,
        d_wavenum: float|int,
        output: int=0
):
    # 导入voigt拟合包：为什么在函数外部导入无效？
    import voigt_fit

    # 输入参数
    # gas_name = 'NH3'        #气体名称
    # T = 100                 #温度/K
    # P = 1                   #气体压力/atm
    # X = 0.01                #气体浓度，无量纲
    # L = 800                 #光程长度/cm
    # M = 17.026549           #气体的摩尔质量/(g/mol)
    # wavenum_start = 6611.7  #开始波数/(cm-1)
    # wavenum_stop = 6613.3   #结束波数/(cm-1)
    # d_wavenum = 0.001       #波数间隔/(cm-1)

    # 保存输出文件？(1=yes, 0=no)
    # output = 1

    this_path = os.path.dirname(os.path.abspath(__file__))
    Q, hitran, column = dp.load_hitran(this_path, this_path, gas_name, wavenum_start)
    # print('[nu, sw, gamma_air, gamma_self, n_air, delta_air, a, elower]')
    # print(column)
    wavenum = np.arange(wavenum_start, wavenum_stop, d_wavenum)

    ST = voigt_fit.st_unit_conversion(Q, T, hitran)
    voigt_fit = voigt_fit.mclean_fit(Q, hitran, wavenum, X, T, M, P)

    mpl.rcParams['font.family'] = 'Times New Roman'

    # Transmission
    alpha_nu = voigt_fit*P*X
    A_nu = alpha_nu*L
    if output == 1:
        os.chdir(this_path+r'\result_voigt_fit')
        np.savetxt('A_nu_'+gas_name+'_X = '+str(X)+', T = '+str(T)+' K, P = '+str(P)+' atm, L = '+str(L)+' cm .txt', A_nu)
    plt.figure(figsize=[8,6])
    plt.grid()
    plt.plot(wavenum, A_nu)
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
    if output == 1:
        os.chdir(this_path+r'\result_dispersion')
        np.savetxt('n_nu_'+gas_name+'_X = '+str(X)+', T = '+str(T)+' K, P = '+str(P)+' atm, L = '+str(L)+' cm .txt', n_nu)
    plt.figure(figsize=[8,6])
    plt.plot(wavenum, n_nu, color='orange')
    plt.grid()
    plt.xlabel('Wavenum/(cm-1)')
    plt.ylabel('n(ν)')
    plt.show()

if __name__ == '__main__':
    dispersion_simulation(
        'NH3', 300, 1, 0.01, 800, 17.026549,
        6611.7, 6613.3, 0.001, 0)