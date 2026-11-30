import os
import numpy as np
import math
import matplotlib.pyplot as plt
from typing import Any
from numpy import dtype, ndarray, complex128
from numpy.ma import MaskedArray
from numpy.ma.core import zeros_like

import data_preprocess as dp
import config
import voigt_fit

def dispersion_spectrum_sim(
        gas_name: str,
        T: float|int,
        P: float|int,
        X: float|int,
        L: float|int,
        M: float|int,
        wavenum_start: float|int,
        wavenum_stop: float|int,
        d_wavenum: float|int,
        show_figure: bool|int=False,
        output: bool|int=False
) -> tuple[Any, ndarray[tuple[Any, ...], dtype[Any]]]:
    """
    :param gas_name: 气体名称
    :param T: 温度/K
    :param P: 气体压力/atm
    :param X: 气体浓度，无量纲
    :param L: 光程长度/cm
    :param M: 气体的摩尔质量/(g/mol)
    :param wavenum_start: 开始波数/(cm-1)
    :param wavenum_stop: 结束波数/(cm-1)
    :param d_wavenum: 波数间隔/(cm-1)
    :param show_figure: 绘图？(True/1=yes, False/0=no)
    :param output: 保存输出文件？(True/1=yes, False/0=no)
    :return: A_nu, n_nu

    使用Mclean模拟吸收谱，再利用K-K关系计算出色散谱。在高浓度（接近100%）的时候有一定误差。
    """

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

    ST = voigt_fit.st_unit_conversion(Q, hitran, T)
    fit = voigt_fit.mclean_fit(Q, hitran, wavenum, X, T, M, P)

    plt.rcParams['font.family'] = 'Times New Roman'

    # Transmission
    alpha_nu = fit*P*X
    A_nu = alpha_nu*L
    if output == 1:
        os.chdir(this_path+r'\result_voigt_fit')
        np.savetxt('A_nu_'+gas_name+'_X = '+str(X)+', T = '+str(T)+' K, P = '+str(P)+' atm, L = '+str(L)+' cm .txt', A_nu)
    if show_figure == 1:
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
    if show_figure == 1:
        plt.figure(figsize=[8,6])
        plt.plot(wavenum, n_nu, color='orange')
        plt.grid()
        plt.xlabel('Wavenum/(cm-1)')
        plt.ylabel('n(ν)')
        plt.show()

    return A_nu, n_nu

def dispersion_sensor_sim(
        gas_name: str,
        T: float|int,
        P: float|int,
        X: float|int,
        L:int|float,
        f_modulation:int|float,
        A_nu:np.ndarray,
        n_nu:np.ndarray,
        wavenum_start: float|int,
        wavenum_stop: float|int,
        d_wavenum: float|int,
        show_figure: bool|int=False,
        output: bool|int=False
) -> MaskedArray[tuple[Any, ...], dtype[complex128]]:
    """
    :param gas_name: 气体名称*
    :param T: 温度/K*
    :param P: 气体压力/atm*
    :param X: 气体浓度，无量纲*
    :param L: 光程长度/cm
    :param f_modulation: EOM调制频率/Hz
    :param wavenum_start: 开始波数/(cm-1)
    :param wavenum_stop: 结束波数/(cm-1)
    :param d_wavenum: 波数间隔/(cm-1)
    :param show_figure: 绘图？(True/1=yes, False/0=no)
    :param output: 保存输出文件？(True/1=yes, False/0=no)
    :return: phi-经过解调后的传感器相位角/°

    利用给出的吸收光谱和色散光谱仿真解调后的传感器相位角。
    （输入参数中带*为非必须参数，仅作为输出文件名用）
    """
    # 输入参数
    # L = 800                 #光程长度/cm
    # wavenum_start = 6611.7  #开始波数/(cm-1)
    # wavenum_stop = 6613.3   #结束波数/(cm-1)
    # d_wavenum = 0.001       #波数间隔/(cm-1))
    # f_modulation = 999e6    #调制频率/Hz

    wavenum = np.arange(wavenum_start, wavenum_stop, d_wavenum)     # [cm^-1]
    wavenum_m = f_modulation / config.c                             # [cm^-1]

    # 生成带索引的n_nu
    wavenum = np.reshape(wavenum, (wavenum.shape[0], 1))
    n_nu = np.reshape(n_nu, (n_nu.shape[0], 1))
    n_nu = np.hstack((wavenum, n_nu))

    # 引入EOM三色光调制
    # omega_0为原光束，波长不变；
    # omega_2, omega_3经调制后波长增减一个omega_m
    wavenum = np.reshape(wavenum, (wavenum.shape[0]))
    wavenum_2 = wavenum + wavenum_m
    wavenum_3 = wavenum - wavenum_m
    n_0 = n_nu[:,1]
    n_2 = np.interp(wavenum_2, wavenum, n_0, np.nan, np.nan)
    n_3 = np.interp(wavenum_3, wavenum, n_0, np.nan, np.nan)

    if show_figure == 1:
        plt.figure(figsize=[8,6])
        plt.plot(wavenum, n_0, label='n0')
        plt.plot(wavenum, n_2, label='n2')
        plt.plot(wavenum, n_3, label='n3')
        plt.legend()
        plt.xlabel('Wavenum/(cm-1)')
        plt.grid()
        plt.show()

    # 计算三色光束经过气体池后产生的色散相位差
    phi_1 = np.zeros_like(wavenum)
    phi_2 = np.zeros_like(wavenum)
    phi_3 = np.zeros_like(wavenum)

    for i in range(wavenum.shape[0]):
        phi_1[i] = 2 * math.pi * wavenum[i] * L * (n_0[i] - 1)
        phi_2[i] = 2 * math.pi * (wavenum[i] + wavenum_m) * L * (n_2[i] - 1)
        phi_3[i] = 2 * math.pi * (wavenum[i] - wavenum_m) * L * (n_3[i] - 1)

    if show_figure == 1:
        plt.figure(figsize=[8,6])
        plt.plot(wavenum, phi_1, label='φ1')
        plt.plot(wavenum, phi_2, label='φ2')
        plt.plot(wavenum, phi_3, label='φ3')
        plt.legend()
        plt.xlabel('Wavenum/(cm-1)')
        plt.grid()
        plt.show()

    # 计算三色光束经过气体池后产生的光场振幅衰减
    A_1 = np.zeros_like(wavenum)
    A_2 = np.zeros_like(wavenum)
    A_3 = np.zeros_like(wavenum)

    for i in range(wavenum.shape[0]):
        A_1[i] = math.exp(-0.5 * A_nu[i])
        A_2[i] = math.exp(-0.5 * np.interp(wavenum_2, wavenum, A_nu)[i])
        A_3[i] = math.exp(-0.5 * np.interp(wavenum_3, wavenum, A_nu)[i])

    # 根据旋转矢量法计算传感器得到的相位差
    phi_upper = zeros_like(wavenum)
    phi_lower = zeros_like(wavenum)
    phi = zeros_like(wavenum)
    for i in range(wavenum.shape[0]):
        phi_upper[i] = A_2[i] * math.sin(phi_1[i] - phi_2[i]) + A_3[i] * math.sin(phi_3[i] - phi_1[i])
        phi_lower[i] = A_2[i] * math.cos(phi_1[i] - phi_2[i]) + A_3[i] * math.cos(phi_3[i] - phi_1[i])
        phi[i] = math.atan(phi_upper[i] / phi_lower[i])
    phi = phi * 180 / math.pi

    if output == 1:
        this_path = os.path.dirname(os.path.realpath(__file__))
        os.chdir(this_path+r'\result_dispersion')
        np.savetxt('sensorPhase_'+gas_name+'_X = '+str(X)+', T = '+str(T)+' K, P = '+str(P)+' atm, L = '+str(L)+' cm, f_m = '+str(f_modulation)+'.txt', phi)
    if show_figure == 1:
        plt.figure(figsize=[8,6])
        plt.plot(wavenum, phi)
        plt.xlabel('Wavenum/(cm-1)')
        plt.ylabel('Phase/°')
        plt.grid()
        plt.show()

    return phi

if __name__ == '__main__':
    A_nu, n_nu = dispersion_spectrum_sim(
        'NH3', 300, 1, 10e-6, 800, 17.026549,
        6611.7, 6613.3, 0.001, False)
    dispersion_sensor_sim('NH3', 300, 1, 10e-6, 800, 999e6, A_nu, n_nu,
                          6611.7, 6613.3, 0.001, True)