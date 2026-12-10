import data_preprocess as dp
import matplotlib.pyplot as plt
import numpy as np

# 读取数据
data, label = dp.loadfile_accord_txt(r'D:\科研文件\xianhushuju', 'train.txt')
nu = np.arange(1, data.shape[0]+1, 1, dtype=int)

plt.plot(nu, data)
plt.title('Raw data')
plt.xlabel('Data point')
plt.ylabel('Voltage')
plt.show()

# 截取感兴趣的部分
start_point = 200
end_point = 1000
sample_rate = 200e3
data = data[start_point:end_point]
print(data.shape)

# 时间-波数转换
# 具体转换原理可参考Etalon转换.md

# 1. 时间-波数转换
# 2. 基线拟合