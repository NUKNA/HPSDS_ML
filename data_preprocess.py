import numpy as np
import matplotlib.pyplot as plt
import os

name_mid = 'ppm_run'
name_suf = '.txt'

def loadfile(data_path, name_pre, x_sequence, runtime_start:int=1, runtime_end:int=3):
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
    label = np.empty([1,1], 'float64')
    label[0][0] = x_sequence[0]
    if data.ndim != 1:
        data = np.delete(data, 1, 1)
        for i in range(runtime_start + 1, runtime_end + 1):
            label = np.append(label, [x_sequence[0]])
            temp = np.loadtxt(name_pre + str(x_sequence[0]) + name_mid + str(i) + name_suf)
            temp = np.delete(temp, 1, 1)
            data = np.hstack((data, temp))
        for k in range(1,len(x_sequence)):
            for i in range(runtime_start, runtime_end + 1):
                label = np.append(label, [x_sequence[k]])
                temp = np.loadtxt(name_pre + str(x_sequence[k]) + name_mid + str(i) + name_suf)
                temp = np.delete(temp, 1, 1)
                data = np.hstack((data, temp))
    else:
        data = data.reshape(-1,1)
        for i in range(runtime_start + 1, runtime_end + 1):
            label = np.append(label, [x_sequence[0]])
            temp = np.loadtxt(name_pre + str(x_sequence[0]) + name_mid + str(i) + name_suf)
            temp = temp.reshape(-1,1)
            data = np.hstack((data, temp))
        for k in range(1,len(x_sequence)):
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
    label = np.empty([1,1], 'float64')
    label[0][0] = x_sequence[0]
    if data.ndim != 1:
        data = np.delete(data, 1, 1)
        for k in range(1,len(x_sequence)):
            label = np.append(label, [x_sequence[k]])
            temp = np.loadtxt(name_pre + str(x_sequence[k]) + name_mid + str(run_number) + name_suf)
            temp = np.delete(temp, 1, 1)
            data = np.hstack((data, temp))
    else:
        data = data.reshape(-1,1)
        for k in range(1,len(x_sequence)):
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
        file_list = file_list.reshape(1,-1)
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
            data, label = loadfile(file_list[0][0], file_list[0][1], x_sequence, int(file_list[0][3]), int(file_list[0][4]))
        else:
            data, label = loadfile(file_list[0][0], file_list[0][1], x_sequence)
    #之后行的数据
    for i in range(1,file_list.shape[0]):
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
            x_temp, y_temp = loadfile(file_list[i][0], file_list[i][1], x_sequence, int(file_list[i][3]), int(file_list[i][4]))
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
    q = np.loadtxt('Q_'+gas_name+'.txt', dtype=float, encoding='UTF-8')
    os.chdir(st_path)
    try:
        st = np.loadtxt('ST_'+gas_name+'_'+str(start_wavenum)+'.txt', dtype=float, delimiter=',', encoding='UTF-8')
        hitran_column = np.loadtxt('ST_'+gas_name+'_'+str(start_wavenum)+'.txt', dtype=str, delimiter=',', max_rows=1, encoding='UTF-8')
    except ValueError:
        st = np.loadtxt('ST_'+gas_name+'_'+str(start_wavenum)+'.txt', dtype=float, delimiter=',', skiprows=1, encoding='UTF-8')
        hitran_column = np.loadtxt('ST_'+gas_name+'_'+str(start_wavenum)+'.txt', dtype=str, delimiter=',', max_rows=1, encoding='UTF-8')
    return q, st, hitran_column

def normalization(data:np.ndarray, minmax:bool=False):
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

def denormalization(data:np.ndarray, data_min, data_max):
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

def slice(data, slice_start:int, slice_end:int, show:int|bool = False):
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
        data = np.delete(data, range(slice_end-slice_start, init_len-slice_start), 1)
    else:
        init_len = data.shape[0]
        data = np.delete(data, range(0, slice_start), 0)
        data = np.delete(data, range(slice_end-slice_start, init_len-slice_start), 0)
    if show:
        plt.figure(None, [8,6], 300)
        plt.plot(np.arange(data.shape[1]), data.transpose())
        # plt.xlim(slice_start, slice_end)
        plt.xlabel('Data point')
        plt.ylabel('Signal')
        plt.show()
    return data

if __name__=='__main__':
    data_baseline, label = loadfile(r'D:\科研文件\xianhushuju\20260610.2_8m',
                             '20260610_[1]REF[2]DAS_MPC8m_NH3_1512nm_CtrlT17.9667_EOM10V_RF999MHz5MHz_Scan100Hz0mA100mA_Sample200kHz1k_avg100_',
                             [0])
    data, label1 = loadfile(r'D:\科研文件\xianhushuju\20260610.2_8m',
                                    '20260610_[1]REF[2]DAS_MPC8m_NH3_1512nm_CtrlT17.9667_EOM10V_RF999MHz5MHz_Scan100Hz0mA100mA_Sample200kHz1k_avg100_',
                                    [5000])
    end = 1000
    data_baseline = slice(data_baseline[:,0], 200, end)
    data = slice(data[:,0], 200, end)
    plt.figure(None, [8,6], 300)
    plt.plot(data_baseline)
    plt.plot(data)
    plt.show()

    left = 100
    right = 100
    data_baseline_left = data_baseline[0:left]
    data_baseline_right = data_baseline[data_baseline.shape[0]-right:data_baseline.shape[0]]
    data_left = data[0:left]
    data_right = data[data.shape[0]-right:data.shape[0]]
    x = np.conj(data_baseline_left, data_baseline_right)
    y = np.conj(data_left, data_right)

    baseFit_coeff = np.polyfit(x,y,1)
    baseFit = np.polyval(baseFit_coeff,data_baseline)

    plt.figure(None, [8,6], 300)
    plt.plot(data)
    plt.plot(baseFit)
    plt.plot(x,y)
    plt.show()