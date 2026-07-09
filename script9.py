import numpy as np


print("=== 创建数组 ===")

arr1d = np.array([1, 2, 3, 4, 5])
print("1D:", arr1d)


arr2d = np.array([[1, 2, 3], [4, 5, 6]])
print("2D:\n", arr2d)


arr3d = np.array([[[1, 2, 3], [4, 5, 6]],
                  [[7, 8, 9], [10, 11, 12]]])
print("3D:\n", arr3d)
zeros = np.zeros((3, 4))
ones = np.ones((2, 3, 2))
eye = np.eye(4)
random_arr = np.random.rand(3, 3)
print("zeros:\n", zeros)
print("ones:\n", ones)
print("eye:\n", eye)
print("random:\n", random_arr)

print("\n=== 索引与切片 ===")

print("arr1d[2]:", arr1d[2])
print("arr1d[1:4]:", arr1d[1:4])


print("arr2d[0, 1]:", arr2d[0, 1])
print("arr2d[1, :]:", arr2d[1, :])
print("arr2d[:, 0:2]:\n", arr2d[:, 0:2])
print("arr3d[0, 1, 2]:", arr3d[0, 1, 2])
print("arr3d[1, :, :]:\n", arr3d[1, :, :])

indices = [0, 2, 4]
print("arr1d[[0,2,4]]:", arr1d[indices])

mask = arr1d > 2
print("arr1d > 2:", arr1d[mask])

print("\n=== 形状变换 ===")
arr = np.arange(12)
print("原始:", arr)


reshaped = arr.reshape(3, 4)
print("reshape(3,4):\n", reshaped)


resized = np.resize(arr, (2, 8))
print("resize(2,8):\n", resized)


flat = reshaped.flatten()
print("flatten:", flat)

raveled = reshaped.ravel()
print("ravel:", raveled)


transposed = reshaped.T
print("转置:\n", transposed)


arr3d_trans = np.transpose(arr3d, (1, 0, 2))
print("transpose(1,0,2) shape:", arr3d_trans.shape)


print("\n=== 矩阵运算 ===")
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])


add = A + B
print("A+B:\n", add)

mul_elem = A * B
print("A*B (元素乘):\n", mul_elem)

dot = np.dot(A, B)
print("A dot B:\n", dot)

print("A.T:\n", A.T)

try:
    inv = np.linalg.inv(A)
    print("A的逆:\n", inv)
except np.linalg.LinAlgError:
    print("A不可逆")

det = np.linalg.det(A)
print("det(A):", det)

print("\n=== 随机数据统计 ===")
data = np.random.normal(loc=0, scale=1, size=1000)

print("均值:", np.mean(data))
print("中位数:", np.median(data))
print("标准差:", np.std(data))
print("方差:", np.var(data))
print("最小值:", np.min(data))
print("最大值:", np.max(data))
print("25%分位数:", np.percentile(data, 25))
print("75%分位数:", np.percentile(data, 75))


print("前5个累积和:", np.cumsum(data)[:5])
print("前5个累积积:", np.cumprod(data[:5]))


hist, bins = np.histogram(data, bins=10)
print("直方图频数:", hist)
print("区间边界:", bins)

data2 = np.random.normal(0, 1, 1000)
corr = np.corrcoef(data, data2)
print("相关系数矩阵:\n", corr)