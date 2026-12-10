# 1D-CNN
利用HPSDS和一维卷积神经网络反演气体浓度。

## 更新历史

### 2026/12/10 Update
- 修复输出单位'ppm'的bug.
- 完成`etalon_to_wavenum`函数编写。

### 2026/11/30 Update
- 完成传感器相位角仿真（采用简化后的公式方法）
- 简化后的公式(Eq 18)：
$$
\varphi=\tan^{-1}\frac{A_2'\sin(\varphi_1-\varphi_2)+A_3'\sin(\varphi_3-\varphi_1)}{A_2'\cos(\varphi_1-\varphi_2)+A_3'\cos(\varphi_3-\varphi_1)}
$$
不考虑强度调制的频率调制带来的影响，直接计算相位角。
- 重排README.md更新历史顺序（近期->更早）

### 2026/11/24 Update
- Mclean模拟已基本正确，在100%氨气下存在误差（持续测试中……）

### 2026/11/23 Update
- 新增光谱模拟功能，吸收谱的Mclean数值上还存在问题；Humlicek还在开发中；色散谱还存在问题，解决中……

### 2026/10/15 Update
- 可以读取部分运行次数数据。

### 2026/10/13 Update
- 将数据读取、归一化和裁切全部封装到`data_preprocess.py`中，删除文件`loadfile.py`。

### 2026/10/8 Update
- 加入了将隐藏层可视化的功能（持续开发中……）。

### 2026/9/29 Update.2
- 将复杂的模型设置移出，另设文件`model_config.py`
 
### 2026/9/29 Update
- 在`load_file.py`中新增函数`load_accord_txt`，简化了读取文件的流程；并且不用每次都修改代码，而是修改外部txt文件。

### 2026/9/23 Update
- 修正了“当只有单列数据导入时，数据形状(Shape)不正确”的问题；
- 新增加函数"load_the_runtime"，用于导入单次runtime数据。

### 2026/9/17 Update
目前只有 **main.py** 和 **loadfile.py** 文件可直接运行。其他文件代码可做参考，但不保证正确性。