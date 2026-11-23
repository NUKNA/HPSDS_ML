from typing import Any
import numpy as np
import math
from numpy import dtype, ndarray
import config


def st_unit_conversion(Q: ndarray[tuple[Any, ...], dtype[Any]], T: int, T_0: int, c: int, h: float,
                       hitran: ndarray[tuple[Any, ...], dtype[Any]], k: float) -> ndarray[tuple[Any, ...], dtype[Any]]:
    Q_T0 = Q[T_0, 1]
    Q_T = Q[T, 1]
    ST_0 = hitran[:, 1] * 2.4797e19  # ST单位转换
    E = hitran[:, 6]
    # 计算S(T)
    ST = np.zeros([hitran.shape[0], 2], dtype=float)
    for i in range(hitran.shape[0]):
        ST[i, 0] = hitran[i, 0]
        ST[i, 1] = (ST_0[i] * (Q_T0 / Q_T) * (T_0 / T) * math.exp((-1) * h * c * E[i] / k * (1 / T - 1 / T_0)) *
                    (1 - math.exp((-1) * h * c * hitran[i, 0] / (k * T))) / (
                            1 - math.exp((-1) * h * c * hitran[i, 0] / (k * T_0))))
    return ST


def mclean_fit(Q: np.ndarray, hitran: np.ndarray, wavenum: np.ndarray, T: int, M: float, P: int):
    """
    :param Q: 气体的配分函数
    :param hitran: 来自HITRAN的数据，**注意排列方式**
    :param wavenum: 波数列
    :param T: 气体温度
    :param M: 气体相对分子质量
    :param P: 气体压强
    :return: ST-单位转换后的S(T)，单位为cm-2atm-1; vogit_fit-Mclean方法的voigt拟合

    对于多吸收峰的气体，需要每个峰单独计算，乘以S(T)后再加起来
    """

    ST = st_unit_conversion(Q, T, config.T_0, config.c, config.h, hitran, config.k)

    # 洛伦兹和高斯展宽
    delta_G = 2 * 3.581e-7 * ST[:, 0] * math.sqrt(T / M)
    delta_L = 2 * hitran[:, 2] * (config.T_0 / T) ** hitran[:, 4] * P

    # Voigt的x, y
    x = np.zeros([hitran.shape[0], wavenum.shape[0]], dtype=float)
    for i in range(hitran.shape[0]):
        for j in range(wavenum.shape[0]):
            x[i, j] = 2 * math.sqrt(math.log(2)) / delta_G[i] * (wavenum[j] - hitran[i, 0])
    y = math.sqrt(math.log(2)) * delta_L / delta_G

    # Mclean parameters
    A = [-1.2150, -1.3509, -1.2150, -1.3509]
    B = [ 1.2359,  0.3786, -1.2359, -0.3786]
    C = [-0.3085,  0.5906, -0.3085,  0.5906]
    D = [ 0.0210, -1.1858, -0.0210,  1.1858]

    Vx_y = np.zeros([hitran.shape[0], wavenum.shape[0]], dtype=float)
    for k in range(hitran.shape[0]):
        for j in range(wavenum.shape[0]):
            for i in range(4):
                Vx_y[k, j] = Vx_y[k, j] + (C[i] * (y[k] - A[i]) + D[i] * (x[k, j] - B[i])) / (
                        (y[k] - A[i]) ** 2 + (x[k, j] - B[i]) ** 2)

    voigt_fit_single = np.zeros([hitran.shape[0], wavenum.shape[0]], dtype=float)
    for k in range(hitran.shape[0]):
        for j in range(wavenum.shape[0]):
            voigt_fit_single[k, j] = voigt_fit_single[k, j] + math.sqrt(math.log(2) / math.pi) / delta_G[k] * Vx_y[k, j]

    # plt.plot(wavenum, voigt_fit_single.T)
    # plt.show()

    voigt_fit = np.zeros(wavenum.shape[0], dtype=float)
    for i in range(wavenum.shape[0]):
        voigt_fit[i] = np.sum(voigt_fit_single[:, i])
    return voigt_fit


def humlicek_fit(Q: np.ndarray, hitran: np.ndarray, wavenum: np.ndarray, T: int, M: float, P: int):
    ST = st_unit_conversion(Q, T, config.T_0, config.c, config.h, hitran, config.k)

    # 洛伦兹和高斯展宽
    delta_G = 2 * 3.581e-7 * ST[:, 0] * math.sqrt(T / M)
    delta_L = 2 * hitran[:, 2] * (config.T_0 / T) ** hitran[:, 4] * P

    # Voigt的x, y
    x = np.zeros([hitran.shape[0], wavenum.shape[0]], dtype=float)
    for i in range(hitran.shape[0]):
        for j in range(wavenum.shape[0]):
            x[i, j] = 2 * math.sqrt(math.log(2)) / delta_G[i] * (wavenum[j] - hitran[i, 0])
    y = math.sqrt(math.log(2)) * delta_L / delta_G
    z = complex(x, -y)
    s = abs(x) + y
    if s >= 15:                                                                 # Region 1
        w = z * 0.5641896 / (0.5 + z * z)
    elif s >= 5.5:                                                              # Region 2
        u = z * z
        w = z * (1.410474 + u * 0.5641896) / (0.75 + z * (3 + u))
    elif y >= (195 * abs(x) - 0.176):                                           # Region 3
        w_upper = 16.4955 + z * (20.20933 + z * (11.96482 + z * (3.778987 + z * 0.5642236)))
        w_lower = 16.4955 + z * (38.82363 + z * (39.27121 + z * (21.69274 + z * (6.699398 + z))))
        w = w_upper / w_lower
    else:                                                                       # Region 4
        u = z*z
        w_upper = z * (36183.31 - u * (3321.9905 - u * (1540.787 - u * (219.0313 - u * (35.76683 - u * (1.320522 - u * 0.56419))))))
        w_lower = (32066.6 - u * (24322.84 - u * (9022.228 - u * (2186.181 - u * (364.2191 - u * (61.57037 - u * (1.841439 - u)))))))
        w = w_upper / w_lower
        w = complex(math.exp(u.real)*math.cos(u.img),0) - w
    w = w.real
    voigt_fit = 2 * math.sqrt(math.log(2) / math.pi) / delta_G * w
