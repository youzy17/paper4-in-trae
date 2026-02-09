import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 1. 定义肖特基二极管 I–V 曲线
# -----------------------------
def schottky_IV(V, Is=1e-12, n=1.05, T=300):
    """肖特基二极管 I-V 特性: I = Is * (exp(qV / nkT) - 1)"""
    q = 1.602e-19   # 电子电荷
    k = 1.381e-23   # 玻尔兹曼常数
    return Is * (np.exp(q * V / (n * k * T)) - 1)

# -----------------------------
# 2. 定义常见激活函数
# -----------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.1):
    return np.where(x > 0, x, alpha * x)

def softplus(x):
    return np.log1p(np.exp(x))

def dsigmoid(x):
    s = sigmoid(x)
    return s * (1 - s)

def dtanh(x):
    t = np.tanh(x)
    return 1 - t * t

def drelu(x):
    return (x > 0).astype(float)

def dleaky_relu(x, alpha=0.1):
    return np.where(x > 0, 1.0, alpha)

def dsoftplus(x):
    return sigmoid(x)

# -----------------------------
# 3. 生成数据
# -----------------------------
V = np.linspace(-0.6, 1.6, 400)       # 电压范围（V）
x = np.linspace(-2, 2, 400)           # 激活函数输入范围

I = schottky_IV(V)                    # 肖特基二极管电流

# -----------------------------
# 4. 绘图
# -----------------------------
plt.figure(figsize=(10, 6))

# (1) 肖特基 I-V
plt.subplot(1, 2, 1)
plt.plot(V, I, 'r', linewidth=2)
plt.title('SBD I–V', fontsize=13)
plt.xlabel(' V (V)')
plt.ylabel(' I (A)')
plt.grid(True, which='both')
plt.yscale('symlog')   # 使用对称对数坐标显示指数关系



# (2) 常见激活函数
plt.subplot(1, 2, 2)
plt.plot(x, sigmoid(x), label='Sigmoid', linewidth=2)
plt.plot(x, tanh(x), label='Tanh', linewidth=2)
plt.plot(x, relu(x), label='ReLU', linewidth=2)
plt.plot(x, leaky_relu(x), label='Leaky ReLU', linewidth=2)
plt.plot(x, softplus(x), label='Softplus', linewidth=2)
plt.title('Activation Fuction', fontsize=13)
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.figure(figsize=(10, 6))
plt.plot(x, dsigmoid(x), label='Sigmoid\'')
plt.plot(x, dtanh(x), label='Tanh\'')
plt.plot(x, drelu(x), label='ReLU\'')
plt.plot(x, dleaky_relu(x), label='Leaky ReLU\'')
plt.plot(x, dsoftplus(x), label='Softplus\'')
plt.title('Activation Derivatives', fontsize=13)
plt.xlabel('x')
plt.ylabel("f'(x)")
plt.legend()
plt.grid(True)
plt.show()
