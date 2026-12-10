import data_preprocess as dp
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import os
import numpy as np


def etalon_to_wavenum(data_path: str,
                      name_pre: str,
                      L: int | float,
                      n: int | float,
                      sample_rate: int | float,
                      runtime_start: int = 1,
                      runtime_end: int = 3):
    """
    :param data_path: 文件路径
    :param name_pre: 文件名前缀，直到run_
    :param L: 标准具光程长度(cm)
    :param n: 标准具折射率（在Refraction Index网站上查询）
    :param sample_rate: 采样频率
    :param runtime_start: 运行次数开始（默认为1）
    :param runtime_end: 运行次数结束（默认为3）
    :return: 10次多项式系数，4次多项式系数

    读取Etalon的数据并进行时间-波数转换，返回拟合的多项式系数。
    如果寻峰结果不是很好，需要手动调整裁切范围和寻峰函数参数。
    """

    # 读取数据
    os.chdir(data_path)
    name_suf = '.txt'
    data = np.loadtxt(name_pre + str(runtime_start) + name_suf)
    data = data.reshape(-1, 1)
    for i in range(runtime_start + 1, runtime_end + 1):
        temp = np.loadtxt(name_pre + str(i) + name_suf)
        temp = temp.reshape(-1, 1)
        data = data + temp
    data = data / (runtime_end - runtime_start + 1)

    plt.figure(None, [8, 6], 300)
    plt.plot(data, linewidth=0.5)
    plt.title('Raw data')
    plt.xlabel('Data point')
    plt.ylabel('Voltage')
    plt.show()

    # 截取感兴趣的部分
    start_point = 1500
    end_point = 10000
    data = dp.slice(data, start_point, end_point)

    # 寻峰位置
    data = data.reshape(-1)
    peaks = find_peaks(data, distance=10, prominence=0.005, width=4)
    peaks = np.asarray(peaks[0])

    # 务必检查每个峰值是否被圈出，是否有多余，做到不重不漏！
    plt.figure(1, [8, 6], 300)
    plt.plot(range(start_point, end_point), data, linewidth=0.5)
    for i in peaks:
        plt.scatter(start_point + i, data[i], s=1, color='red')
    plt.title('Find peaks')
    plt.xlabel('Data point')
    plt.ylabel('Etalon signal')
    plt.show()

    # 时间-波数转换
    tran_coeff = range(peaks.shape[0])
    tran_coeff = np.flip(tran_coeff)
    peaks_timepoint = np.zeros([peaks.shape[0]], dtype=float)
    for i in range(peaks.shape[0]):
        peaks_timepoint[i] = (peaks[i] + start_point) / sample_rate

    wavenum = np.zeros([peaks.shape[0]], dtype=float)
    for i in range(tran_coeff.shape[0]):
        wavenum[i] = tran_coeff[i] * (1 / (2 * n * L))

    # 多项式拟合
    coefficient_4 = np.polyfit(peaks_timepoint, wavenum, 4)
    coefficient_10 = np.polyfit(peaks_timepoint, wavenum, 10)
    plt.figure(None, [8, 6], 300)
    plt.plot(peaks_timepoint, wavenum, label='Origin data')
    plt.plot(peaks_timepoint, np.polyval(coefficient_4, peaks_timepoint), label='4rd order polynomial')
    plt.plot(peaks_timepoint, np.polyval(coefficient_10, peaks_timepoint), label='10rd order polynomial')
    plt.legend()
    plt.title('Data point to wavenumber')
    plt.xlabel('Time/s')
    plt.ylabel('Wavenumber/(cm-1)')
    plt.show()

    return coefficient_10, coefficient_4


if __name__ == '__main__':
    order10, order4 = etalon_to_wavenum(r'D:\科研文件\xianhushuju\20260611\etalon',
                      '20260611_MPC9cm_NH3_1512nm_CtrlT17.9667_EOM10V_RF999MHz5MHz_Scan100Hz0mA100mA_Sample2MHz10k_avg100_etalon_run',
                      12, 3.7823, 2e6)
    print(f'order10: {order10}')
    print(f'order4: {order4}')