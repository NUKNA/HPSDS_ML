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


def output_file(
        data_name: str,
        data: ndarray[tuple[Any, ...], dtype[Any]],
        gas_name: str,
        L: float | int,
        P: float | int,
        T: float | int,
        X: float | int,
        x_unit: str | None = None,
        f: float | int | None = None,
):
    if f is None:
        if x_unit is None:
            np.savetxt(
                data_name + '_' + gas_name + '_X = ' + str(X) + ', T = ' + str(T) + ' K, P = ' + str(
                    P) + ' atm, L = ' + str(
                    L) + ' cm.txt', data)
        else:
            X = X * 1e6
            np.savetxt(
                data_name + '_' + gas_name + '_X = ' + str(X) + ' ppm, T = ' + str(T) + ' K, P = ' + str(
                    P) + ' atm, L = ' + str(
                    L) + ' cm.txt', data)
    else:
        if x_unit is None:
            np.savetxt(
                'sensorPhase_' + gas_name + '_X = ' + str(X) + ', T = ' + str(T) + ' K, P = ' + str(
                    P) + ' atm, L = ' + str(
                    L) + ' cm, f_m = ' + str(f) + ' Hz.txt', data)
        else:
            X = X * 1e6
            np.savetxt(
                'sensorPhase_' + gas_name + '_X = ' + str(X) + ' ppm, T = ' + str(T) + ' K, P = ' + str(
                    P) + ' atm, L = ' + str(
                    L) + ' cm, f_m = ' + str(f) + ' Hz.txt', data)


def dispersion_spectrum_sim(
        gas_name: str,
        T: float | int,
        P: float | int,
        X: float | int,
        L: float | int,
        M: float | int,
        wavenum_start: float | int,
        wavenum_stop: float | int,
        d_wavenum: float | int,
        x_unit: str | None = None,
        show_figure: bool | int = False,
        output_path: str | None = None,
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
    :param output_path: 输出文件夹路径，留空不输出
    :param x_unit: 浓度X的输入输出单位，留空为无量纲
    :return: A_nu, n_nu

    使用Mclean模拟吸收谱，再利用K-K关系计算出色散谱。在高浓度（接近100%）的时候有一定误差。
    """
    if x_unit is not None:
        X = X / 1e6

    this_path = os.path.dirname(os.path.abspath(__file__))
    Q, hitran, column = dp.load_hitran(this_path, this_path, 'NH3', wavenum_start)
    # print('[\'nu\', \'sw\', \'gamma_air\', \'gamma_self\', \'n_air\', \'a\', \'elower\']')
    # print(column)
    wavenum = np.arange(wavenum_start, wavenum_stop, d_wavenum)

    fit = voigt_fit.mclean_fit(Q, hitran, wavenum, X, T, M, P)

    plt.rcParams['font.family'] = 'Times New Roman'

    # Transmission
    alpha_nu = fit * P * X
    A = alpha_nu * L
    if output_path is not None:
        try:
            os.chdir(output_path + r'\result_voigt_fit')
            output_file('A_nu', A, gas_name, L, P, T, X, x_unit)
        except FileNotFoundError:
            os.chdir(output_path)
            os.makedirs('result_voigt_fit')
            output_file('A_nu', A, gas_name, L, P, T, X, x_unit)
    if show_figure == 1:
        plt.figure(figsize=[8, 6])
        plt.grid()
        plt.plot(wavenum, A)
        plt.xlabel('Wavenum/(cm-1)')
        plt.ylabel('Absorbance')
        if x_unit is None:
            plt.title(gas_name + '@' + str(X) + ', ' + str(T) + ' K, ' + str(P) + ' atm, ' + str(L) + ' cm')
        else:
            plt.title(gas_name + '@' + str(X * 1e6) + ' ppm, ' + str(T) + ' K, ' + str(P) + ' atm, ' + str(L) + ' cm')
        plt.show()

    # K-K relationship
    integral = np.zeros(wavenum.shape[0], dtype=float)
    for k in range(wavenum.shape[0]):
        # if k % 1000 == 0:
        #     print(f'Calculating integral of K-K relationship: {k}/{wavenum.shape[0]}')
        #     # plt.plot(wavenum, integral)
        #     # plt.show()
        for i in range(wavenum.shape[0]):
            if wavenum[k] != wavenum[i]:
                integral[i] = integral[i] + alpha_nu[k] / (
                        2 * math.pi * config.c * (wavenum[k] ** 2 - wavenum[i] ** 2)) * d_wavenum
            else:
                integral[i] = integral[i] + 0

    n = 1 + config.c / math.pi * integral
    if output_path is not None:
        try:
            os.chdir(output_path + r'\result_dispersion')
            output_file('n_nu', n, gas_name, L, P, T, X, x_unit)
        except FileNotFoundError:
            os.chdir(output_path)
            os.makedirs('result_dispersion')
            output_file('n_nu', n, gas_name, L, P, T, X, x_unit)
    if show_figure == 1:
        plt.figure(figsize=[8, 6])
        plt.plot(wavenum, n, color='orange')
        plt.grid()
        plt.xlabel('Wavenum/(cm-1)')
        plt.ylabel('n(ν)')
        if x_unit is None:
            plt.title(gas_name + '@' + str(X) + ', ' + str(T) + ' K, ' + str(P) + ' atm, ' + str(L) + ' cm')
        else:
            plt.title(gas_name + '@' + str(X * 1e6) + ' ppm, ' + str(T) + ' K, ' + str(P) + ' atm, ' + str(L) + ' cm')
        plt.show()

    return A, n


def dispersion_sensor_sim(
        gas_name: str,
        T: float | int,
        P: float | int,
        X: float | int,
        L: int | float,
        M: int | float,
        f_modulation: int | float,
        wavenum_start: float | int,
        wavenum_stop: float | int,
        d_wavenum: float | int,
        x_unit: str | None = None,
        show_figure: bool | int = False,
        output_path: str | None = None,
) -> MaskedArray[tuple[Any, ...], dtype[complex128]]:
    """
    :param gas_name: 气体名称
    :param T: 温度/K
    :param P: 气体压力/atm
    :param X: 气体浓度，无量纲
    :param L: 光程长度/cm
    :param M: 气体摩尔质量/(g/mol)
    :param f_modulation: EOM调制频率/Hz
    :param wavenum_start: 开始波数/(cm-1)
    :param wavenum_stop: 结束波数/(cm-1)
    :param d_wavenum: 波数间隔/(cm-1)
    :param show_figure: 绘图？(True/1=yes, False/0=no)
    :param output_path: 输出文件夹路径，留空不输出
    :param x_unit: 浓度X的输入输出单位，留空为无量纲
    :return: phi-经过解调后的传感器相位角/°

    使用Mclean模拟吸收谱，再利用K-K关系计算出色散谱，仿真解调后的传感器相位角。
    """

    wavenum = np.arange(wavenum_start, wavenum_stop, d_wavenum)  # [cm^-1]
    wavenum_m = f_modulation / config.c  # [cm^-1]

    A_nu, n_nu = dispersion_spectrum_sim(gas_name, T, P, X, L, M, wavenum_start, wavenum_stop, d_wavenum, x_unit, show_figure,
                                         output_path)

    if x_unit is not None:
        X = X / 1e6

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
    n_0 = n_nu[:, 1]
    n_2 = np.interp(wavenum_2, wavenum, n_0, np.nan, np.nan)
    n_3 = np.interp(wavenum_3, wavenum, n_0, np.nan, np.nan)

    if show_figure == 1:
        plt.figure(figsize=[8, 6])
        plt.plot(wavenum, n_0, label='n0')
        plt.plot(wavenum, n_2, label='n2')
        plt.plot(wavenum, n_3, label='n3')
        plt.legend()
        plt.xlabel('Wavenum/(cm-1)')
        if x_unit is None:
            plt.title(gas_name + '@' + str(X) + ', ' + str(T) + ' K, ' + str(P) + ' atm, ' + str(L) + ' cm, ' + str(
            f_modulation) + ' Hz')
        else:
            plt.title(gas_name + '@' + str(X * 1e6) + ' ppm, ' + str(T) + ' K, ' + str(P) + ' atm, ' + str(L) + ' cm, ' + str(
            f_modulation) + ' Hz')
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
        plt.figure(figsize=[8, 6])
        plt.plot(wavenum, phi_1, label='φ1')
        plt.plot(wavenum, phi_2, label='φ2')
        plt.plot(wavenum, phi_3, label='φ3')
        plt.legend()
        plt.xlabel('Wavenum/(cm-1)')
        if x_unit is None:
            plt.title(gas_name + '@' + str(X) + ', ' + str(T) + ' K, ' + str(P) + ' atm, ' + str(L) + ' cm, ' + str(
            f_modulation) + ' Hz')
        else:
            plt.title(gas_name + '@' + str(X * 1e6) + ' ppm, ' + str(T) + ' K, ' + str(P) + ' atm, ' + str(L) + ' cm, ' + str(
            f_modulation) + ' Hz')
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

    if output_path is not None:
        try:
            os.chdir(output_path + r'\result_dispersion')
            output_file('sensorPhase_', phi, gas_name, L, P, T, X, x_unit, f_modulation)
        except FileNotFoundError:
            os.chdir(output_path)
            os.makedirs(r'result_dispersion')
            output_file('sensorPhase_', phi, gas_name, L, P, T, X, x_unit, f_modulation)
    if show_figure == 1:
        plt.figure(figsize=[8, 6])
        plt.plot(wavenum, phi)
        plt.xlabel('Wavenum/(cm-1)')
        plt.ylabel('Phase/°')
        if x_unit is None:
            plt.title(gas_name + '@' + str(X) + ', ' + str(T) + ' K, ' + str(P) + ' atm, ' + str(L) + ' cm, ' + str(
            f_modulation) + ' Hz')
        else:
            plt.title(gas_name + '@' + str(X * 1e6) + ' ppm, ' + str(T) + ' K, ' + str(P) + ' atm, ' + str(L) + ' cm, ' + str(
            f_modulation) + ' Hz')
        plt.grid()
        plt.show()

    return phi


if __name__ == '__main__':
    for i in [0, 0.5, 1, 3, 5, 8, 10, 20, 30, 40, 50, 60, 80, 100, 200, 300, 400, 500, 600, 800, 1000, 2000, 3000, 4000,
              5000, 6000, 8000, 10000]:
        dispersion_sensor_sim('NH3', 300, 1, i, 800, 17.026549, 999e6,
                              6611.7, 6613.3, 0.001, 'ppm', True)
