import numpy as np
import matplotlib.pyplot as plt
import os

name_mid = 'ppm_run'
name_suf = '.txt'


def loadfile(data_path, name_pre, x_sequence, runtime_start: int = 1, runtime_end: int = 3):
    """
    读取一个浓度梯度下的数据文件。这些文件的路径、前缀（x ppm前面的部分）应该相同。提供浓度梯度和每个浓度运行次数。

    :param data_path: 数据文件路径
    :param name_pre: 文件名前缀（x ppm前面的部分）
    :param x_sequence: 浓度梯度列表
    :param runtime_start: 每个浓度起始运行序号（默认为1）
    :param runtime_end: 每个浓度结束运行序号（默认为3）
    :return: data, label 对应数据的x, y

    Example
    ----------
    loadfile(r"D:\\Coding\\MachineLearning\\20260611\\8m",
    '20260611_[1]REF[2]DAS_MPC8m_NH3_1512nm_CtrlT17.9667_EOM10V_RF999MHz5MHz_Scan100Hz0mA100mA_Sample200kHz1k_avg100_',
    [0.5, 1, 3, 5, 8, 10, 20, 30, 40, 50, 60, 80, 100, 200, 300, 400, 500, 600, 800, 1000, 2000, 3000,4000, 5000, 6000, 8000, 10000],
    3)
    """
    os.chdir(data_path)
    data = np.loadtxt(name_pre + str(x_sequence[0]) + name_mid + str(runtime_start) + name_suf)
    label = np.empty([1, 1], 'float64')
    label[0][0] = x_sequence[0]
    if data.ndim != 1:
        data = np.delete(data, 1, 1)
        for i in range(runtime_start + 1, runtime_end + 1):
            label = np.append(label, [x_sequence[0]])
            temp = np.loadtxt(name_pre + str(x_sequence[0]) + name_mid + str(i) + name_suf)
            temp = np.delete(temp, 1, 1)
            data = np.hstack((data, temp))
        for k in range(1, len(x_sequence)):
            for i in range(runtime_start, runtime_end + 1):
                label = np.append(label, [x_sequence[k]])
                temp = np.loadtxt(name_pre + str(x_sequence[k]) + name_mid + str(i) + name_suf)
                temp = np.delete(temp, 1, 1)
                data = np.hstack((data, temp))
    else:
        data = data.reshape(-1, 1)
        for i in range(runtime_start + 1, runtime_end + 1):
            label = np.append(label, [x_sequence[0]])
            temp = np.loadtxt(name_pre + str(x_sequence[0]) + name_mid + str(i) + name_suf)
            temp = temp.reshape(-1, 1)
            data = np.hstack((data, temp))
        for k in range(1, len(x_sequence)):
            for i in range(runtime_start, runtime_end + 1):
                label = np.append(label, [x_sequence[k]])
                temp = np.loadtxt(name_pre + str(x_sequence[k]) + name_mid + str(i) + name_suf)
                temp = temp.reshape(-1, 1)
                data = np.hstack((data, temp))
    return data, label


def load_the_runtime(data_path, name_pre, x_sequence, run_number):
    """
    读取一个浓度梯度下的单次运行文件。这些文件的路径、前缀（x ppm前面的部分）应该相同。提供浓度梯度和指定的运行序号。

    :param data_path: 数据文件路径
    :param name_pre: 文件名前缀（x ppm前面的部分）
    :param x_sequence: 浓度梯度列表
    :param run_number: 指定的运行序号
    :return: data, label 对应x, y
    """
    os.chdir(data_path)
    data = np.loadtxt(name_pre + str(x_sequence[0]) + name_mid + str(run_number) + name_suf)
    label = np.empty([1, 1], 'float64')
    label[0][0] = x_sequence[0]
    if data.ndim != 1:
        data = np.delete(data, 1, 1)
        for k in range(1, len(x_sequence)):
            label = np.append(label, [x_sequence[k]])
            temp = np.loadtxt(name_pre + str(x_sequence[k]) + name_mid + str(run_number) + name_suf)
            temp = np.delete(temp, 1, 1)
            data = np.hstack((data, temp))
    else:
        data = data.reshape(-1, 1)
        for k in range(1, len(x_sequence)):
            label = np.append(label, [x_sequence[k]])
            temp = np.loadtxt(name_pre + str(x_sequence[k]) + name_mid + str(run_number) + name_suf)
            temp = temp.reshape(-1, 1)
            data = np.hstack((data, temp))
    return data, label


def loadfile_accord_txt(data_path, txt_file_name):
    """
    根据提供的文件索引列表来读取文件。列表的格式为：

    |数据文件路径|数据文件前缀名（x ppm前面的部分）|浓度梯度（不要带方括号）|运行次数（不填为3，必须都填或者都不填）|

    :param data_path: 文件索引列表文件位置
    :param txt_file_name: 文件索引列表txt文件名（需要带后缀.txt）
    :return: data, label 所有列表中的文件的x, y全部合并在一起
    """
    # 读取文件列表文件
    os.chdir(data_path)
    file_list = np.loadtxt(txt_file_name, dtype=str, encoding='UTF-8')

    # 若只有一行则reshape为(1,-1)
    if file_list.ndim == 1:
        file_list = file_list.reshape(1, -1)
    # print(file_list.shape)

    # 根据每一行的记录读取相应的文件
    data = 0
    label = 0
    # 第一行的数据
    x_sequence = []
    for j in file_list[0][2].split(','):
        try:
            x_sequence.append(int(j))
        except ValueError:
            x_sequence.append(float(j))
        if file_list.shape[1] == 4:
            data, label = loadfile(file_list[0][0], file_list[0][1], x_sequence, 1, int(file_list[0][3]))
        elif file_list.shape[1] == 5:
            data, label = loadfile(file_list[0][0], file_list[0][1], x_sequence, int(file_list[0][3]),
                                   int(file_list[0][4]))
        else:
            data, label = loadfile(file_list[0][0], file_list[0][1], x_sequence)
    # 之后行的数据
    for i in range(1, file_list.shape[0]):
        x_sequence = []
        for j in file_list[i][2].split(','):
            try:
                x_sequence.append(int(j))
            except ValueError:
                x_sequence.append(float(j))
        if file_list.shape[1] == 4:
            x_temp, y_temp = loadfile(file_list[i][0], file_list[i][1], x_sequence, 1, int(file_list[i][3]))
            data = np.hstack((data, x_temp))
            label = np.hstack((label, y_temp))
        elif file_list.shape[1] == 5:
            x_temp, y_temp = loadfile(file_list[i][0], file_list[i][1], x_sequence, int(file_list[i][3]),
                                      int(file_list[i][4]))
            data = np.hstack((data, x_temp))
            label = np.hstack((label, y_temp))
        else:
            x_temp, y_temp = loadfile(file_list[i][0], file_list[i][1], x_sequence)
            data = np.hstack((data, x_temp))
            label = np.hstack((label, y_temp))

    return data, label


def load_hitran(q_path, st_path, gas_name, start_wavenum):
    """
    加载HITRAN数据。
    :param q_path: Q文件位置。文件名必须是Q_气体名，如Q_NH3
    :param st_path: HITRAN文件位置，包含ST, gamma_self等。文件名必须是ST_气体名，如ST_NH3
    :param gas_name: 气体名称。如NH3
    :param start_wavenum: 开始的波数（用于读取文件的文件名）
    :return: Q的列表（第一列为温度/K，第二列为Q），HITRAN文件列表（根据选定的规则排列）
    """
    os.chdir(q_path)
    q = np.loadtxt('Q_' + gas_name + '.txt', dtype=float, encoding='UTF-8')
    os.chdir(st_path)
    try:
        st = np.loadtxt('ST_' + gas_name + '_' + str(start_wavenum) + '.txt', dtype=float, delimiter=',',
                        encoding='UTF-8')
        hitran_column = np.loadtxt('ST_' + gas_name + '_' + str(start_wavenum) + '.txt', dtype=str, delimiter=',',
                                   max_rows=1, encoding='UTF-8')
    except ValueError:
        st = np.loadtxt('ST_' + gas_name + '_' + str(start_wavenum) + '.txt', dtype=float, delimiter=',', skiprows=1,
                        encoding='UTF-8')
        hitran_column = np.loadtxt('ST_' + gas_name + '_' + str(start_wavenum) + '.txt', dtype=str, delimiter=',',
                                   max_rows=1, encoding='UTF-8')
    return q, st, hitran_column


def normalization(data: np.ndarray, minmax: bool = False):
    """
    输入一个数据序列，自动归一化。

    :param data: 输入数据序列，任意维度
    :param minmax: 布偶值，是否需要返回逆归一化所需的最大最小值
    :return: 处理后的序列 ``data``, 序列的最小值 ``data_min`` 和最大值 ``data_max``
    """
    data_min = np.amin(data)
    data_max = np.amax(data)
    for i in range(0, len(data)):
        data[i] = (data[i] - data_min) / (data_max - data_min)
    if minmax:
        return data, data_min, data_max
    else:
        return data


def denormalization(data: np.ndarray, data_min, data_max):
    """
    归一化的反向计算，逆归一化。

    :param data: 输入数据序列
    :param data_min: 归一化前数列的最小值
    :param data_max: 归一化前数列的最大值
    :return: 逆归一化后的数列
    """
    for i in range(0, len(data)):
        data[i] = (data_max - data_min) * data[i] + data_min
    return data


def slice(data, slice_start: int, slice_end: int, show: int | bool = False):
    """
    裁切数据的头尾。

    :param data: 输入数据数列
    :param slice_start: 切片开始点
    :param slice_end: 切片结束点
    """
    # 数据预处理
    # 转置数据
    data = data.transpose()
    # 删除吸收列
    if data.ndim != 1:
        init_len = data.shape[1]
        data = np.delete(data, range(0, slice_start), 1)
        data = np.delete(data, range(slice_end - slice_start, init_len - slice_start), 1)
    else:
        init_len = data.shape[0]
        data = np.delete(data, range(0, slice_start), 0)
        data = np.delete(data, range(slice_end - slice_start, init_len - slice_start), 0)
    if show:
        plt.figure(figsize=[8, 6], dpi=200)
        plt.plot(np.arange(data.shape[1]), data.transpose())
        # plt.xlim(slice_start, slice_end)
        plt.xlabel('Data point')
        plt.ylabel('Signal')
        plt.show()
    data = data.transpose()
    return data


def baseline_fit(data_baseline:np.ndarray,
                 data:np.ndarray,
                 start_point: int,
                 end_point: int,
                 show: int | bool = False):
    # 基线拟合
    x = data_baseline[start_point:end_point]
    y = data[start_point:end_point]
    x = x.reshape(-1)
    y = y.reshape(-1)

    base_fit_coeff = np.polyfit(x, y, 1)
    base_fit = np.polyval(base_fit_coeff, data_baseline)

    if show:
        wavenum = range(start_point, end_point)
        plt.figure(figsize=[8, 6], dpi=200)
        plt.plot(data, label='Signal')
        plt.plot(base_fit, label='Fit')
        plt.scatter(wavenum, y, label='Fitting area', color='pink')
        plt.legend()
        plt.grid()
        plt.xlabel('Data point')
        plt.ylabel('Signal/V')
        plt.title('Base fit')
        plt.show()

    return base_fit


def time_wavenum_convert(etalon_coeff: list,
                         sample_rate: float | int,
                         data_point: np.ndarray,
                         v0: float | int,
                         v0_data: int,
                         start_point: int,
                         show: int | bool = False):
    scan_time = np.zeros([data_point.shape[0]])
    for i in range(data_point.shape[0]):
        scan_time[i] = data_point[i] / sample_rate
    wavenum = np.polyval(etalon_coeff, scan_time)

    v0_wavenum = wavenum[v0_data - start_point]
    wave_delta = np.zeros_like(wavenum)
    for i in range(wave_delta.shape[0]):
        wave_delta[i] = wavenum[i] - v0_wavenum
        wavenum[i] = v0 + wave_delta[i]

    if show:
        plt.figure(figsize=[8, 6], dpi=200)
        plt.plot(wavenum, phase)
        plt.grid()
        plt.xlabel('Wave number/(cm-1)')
        plt.ylabel('Sensor phase/°')
        plt.title('Sensor phase')
        plt.ticklabel_format(useOffset=False, style='plain')
        plt.show()

    return wavenum


if __name__ == '__main__':
    # 读取数据
    data_baseline, label = load_the_runtime(r'D:\科研文件\xianhushuju\20260611\9cm',
                                            '20260611_[1]REF[2]DAS_MPC9cm_NH3_1512nm_CtrlT17.9667_EOM10V_RF999MHz5MHz_Scan100Hz0mA100mA_Sample200kHz1k_avg100_',
                                            [0], 1)
    data, label1 = load_the_runtime(r'D:\科研文件\xianhushuju\20260611\9cm',
                                    '20260611_[1]REF[2]DAS_MPC9cm_NH3_1512nm_CtrlT17.9667_EOM10V_RF999MHz5MHz_Scan100Hz0mA100mA_Sample200kHz1k_avg100_',
                                    [50000], 1)

    plt.figure(figsize=[8, 6], dpi=200)
    plt.plot(data_baseline)
    plt.plot(data)
    plt.grid()
    plt.xlabel('Data point')
    plt.ylabel('Signal/V')
    plt.title('Raw data')
    plt.show()

    # 裁切数据
    start_point = 200
    end_point = 1000
    data_point = np.array(range(start_point, end_point))

    data_baseline = slice(data_baseline, 200, end_point)
    data = slice(data, 200, end_point)

    plt.figure(figsize=[8, 6], dpi=200)
    plt.plot(data_point, data_baseline)
    plt.plot(data_point, data)
    plt.grid()
    plt.xlabel('Data point')
    plt.ylabel('Signal/V')
    plt.title('Sliced')
    plt.show()

    # 基线拟合
    base_fit = baseline_fit(data_baseline, data, 0, 200)

    # 相位差计算
    scale = 100
    phase = (data - data_baseline) * scale

    plt.figure(figsize=[8, 6], dpi=200)
    plt.plot(data_point, phase)
    plt.grid()
    plt.xlabel('Data point')
    plt.ylabel('Phase/°')
    plt.title('Sensor phase')
    plt.show()

    # 时间-波数转换
    wavenum = time_wavenum_convert([2.65756272e+24, -7.01319552e+22, 7.93358108e+20, -5.00190986e+18,
                    1.89778649e+16, -4.26127077e+13, 4.61529505e+10, 1.63272819e+07,
                    -1.56976177e+05, -2.94714347e+00, 1.57259544e+00], 2e6, data_point, 6612.7,
                         594, 200, True)