import numpy as np
import math
import config

def st_unit_conversion(Q:np.ndarray, hitran:np.ndarray, T: float|int) -> np.ndarray:
    """
    :param Q: 气体的配分函数列表
    :param hitran: 来自HITRAN的数据，**注意列的顺序**
    :param T: 气体温度/K
    :return: 单位转换后的S(T)，单位为(cm^-2atm^-1)
    """
    Q_T0 = Q[config.T_0, 1]
    Q_T = Q[T, 1]
    ST_0 = hitran[:, 1] * 7.33951932e21 / config.T_0
    E = hitran[:, 7]
    # 计算S(T)
    ST = np.zeros([hitran.shape[0], 2], dtype=float)
    for i in range(hitran.shape[0]):
        ST[i, 0] = hitran[i, 0]
        ST[i, 1] = (ST_0[i] * (Q_T0 / Q_T) * (config.T_0 / T) * math.exp((-1) * config.h * config.c * E[i] / config.k * (1 / T - 1 / config.T_0)) *
                    (1 - math.exp((-1) * config.h * config.c * hitran[i, 0] / (config.k * T))) / (
                            1 - math.exp((-1) * config.h * config.c * hitran[i, 0] / (config.k * config.T_0))))
    return ST

def mclean_fit(Q: np.ndarray, hitran: np.ndarray, wavenum: np.ndarray,
               X:float|int, T: float|int, M: float|int, P: float|int):
    """
    :param Q: 气体的配分函数列表
    :param hitran: 来自HITRAN的数据，**注意列的顺序**
    :param wavenum: 波数列表
    :param T: 气体温度/K
    :param M: 气体相对分子质量/(g/mol)
    :param P: 气体压强/atm
    :return: vogit_fit

    Mclean方法模拟吸收谱，在高浓度（接近100%）时有一定误差。
    """

    ST = st_unit_conversion(Q, hitran, T)

    voigt_fit = np.zeros(wavenum.shape[0], dtype=float)

    for k in range(hitran.shape[0]):
        # 初始化
        voigt_fit_single = np.zeros(wavenum.shape[0], dtype=float)

        # 压力中心波长平移(Pressure shift)
        delta = hitran[k, 5] * P * (1 - X) * (config.T_0 / T) ** 0.75       # 0.75为氨气的压力偏移温度修正幂指数
        hitran[k, 0] = hitran[k, 0] + delta

        # 洛伦兹展宽系数
        gamma_air_T = hitran[k, 2] * (config.T_0 / T) ** hitran[k, 4]
        gamma_self_T = hitran[k, 3] * (config.T_0 / T) ** 0.62              # 0.62为氨气的自碰撞展宽温度修正幂指数

        # 洛伦兹和高斯展宽
        delta_G = 2 * 3.581e-7 * ST[k, 0] * math.sqrt(T / M)
        delta_L = 2 * (X * gamma_self_T + (1 - X) * gamma_air_T) * P

        # Voigt的x, y
        x = np.zeros(wavenum.shape[0], dtype=float)
        for j in range(wavenum.shape[0]):
            x[j] = 2 * math.sqrt(math.log(2)) / delta_G * (wavenum[j] - hitran[k, 0])
        y = math.sqrt(math.log(2)) * delta_L / delta_G

        # Mclean parameters
        A = [-1.2150, -1.3509, -1.2150, -1.3509]
        B = [ 1.2359,  0.3786, -1.2359, -0.3786]
        C = [-0.3085,  0.5906, -0.3085,  0.5906]
        D = [ 0.0210, -1.1858, -0.0210,  1.1858]

        Vx_y = np.zeros(wavenum.shape[0], dtype=float)
        for j in range(wavenum.shape[0]):
            for i in range(4):
                Vx_y[j] = Vx_y[j] + (C[i] * (y - A[i]) + D[i] * (x[j] - B[i])) / (
                        (y - A[i]) ** 2 + (x[j] - B[i]) ** 2)

        for j in range(wavenum.shape[0]):
            voigt_fit_single[j] = 2 * ST[k, 1] * math.sqrt(math.log(2) / math.pi) / delta_G * Vx_y[j]

        # plt.plot(wavenum, voigt_fit_single.T)
        # plt.show()

        for j in range(wavenum.shape[0]):
            voigt_fit[j] = voigt_fit[j] + voigt_fit_single[j]
    return voigt_fit


def humlicek_fit(Q: np.ndarray, hitran: np.ndarray, wavenum: np.ndarray, T: float|int, M: float|int, P: float|int):
    """
    不要使用，未完成
    """
    ST = st_unit_conversion(Q, hitran, T)

    voigt_fit = np.zeros(wavenum.shape[0], dtype=float)

    for k in range(hitran.shape[0]):
        # 初始化
        voigt_fit_single = np.zeros(wavenum.shape[0], dtype=float)

        # 洛伦兹和高斯展宽
        delta_G = 2 * 3.581e-7 * ST[k, 0] * math.sqrt(T / M)
        delta_L = 2 * hitran[k, 2] * (config.T_0 / T) ** hitran[k, 4] * P

        # Voigt的x, y
        x = np.zeros(wavenum.shape[0], dtype=float)
        for j in range(wavenum.shape[0]):
            x[j] = 2 * math.sqrt(math.log(2)) / delta_G * (wavenum[j] - hitran[k, 0])
        y = math.sqrt(math.log(2)) * delta_L / delta_G

        # 计算w
        for j in range(wavenum.shape[0]):
            z = complex(x[j], -y)
            s = abs(x[j]) + y
            if s >= 15:                                                                 # Region 1
                w = z * 0.5641896 / (0.5 + z * z)
            elif s >= 5.5:                                                              # Region 2
                u = z * z
                w = z * (1.410474 + u * 0.5641896) / (0.75 + z * (3 + u))
            elif y >= (195 * abs(x) - 0.176):                                           # Region 3
                w_upper = 16.4955 + z * (20.20933 + z * (11.96482 + z * (3.778987 + z * 0.5642236)))
                w_lower = 16.4955 + z * (38.82363 + z * (39.27121 + z * (21.69274 + z * (6.699398 + z))))
                w = w_upper / w_lower
            else:                                                                             # Region 4
                u = z * z
                w_upper = z * (36183.31 - u * (3321.9905 - u * (1540.787 - u * (219.0313 - u * (35.76683 - u * (1.320522 - u * 0.56419))))))
                w_lower = (32066.6 - u * (24322.84 - u * (9022.228 - u * (2186.181 - u * (364.2191 - u * (61.57037 - u * (1.841439 - u)))))))
                w = w_upper / w_lower
                w = complex(math.exp(u.real)*math.cos(u.imag),0) - w
            w = w.real
            voigt_fit_single[j] = ST[k, 1] * 2 * math.sqrt(math.log(2) / math.pi) / delta_G * w
            # plt.plot(wavenum, voigt_fit_single)
            # plt.show()
            voigt_fit[j] = voigt_fit[j] + voigt_fit_single[j]
        return voigt_fit