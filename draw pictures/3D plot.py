import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib as mpl
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

# ------------------------------
# 示例数据（你可以用真实数据替换这部分）
# ------------------------------
# 三个自变量 X, Y, Z（假设每个100个点）
np.random.seed(0)
X = np.random.uniform(0, 1, 100)
Y = np.random.uniform(0, 1, 100)
Z = np.random.uniform(0, 1, 100)

# 因变量 T：随便构造一个函数，也可以换成你的 VBR / 电流 / 损耗
T = 2*X + 0.5*Y**2 + np.sin(3*Z)

mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'SimSun', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'axes.linewidth': 0.8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 600,
})
_cmap = 'cividis'

# ------------------------------
# 3D 散点图（像论文统计图）
# ------------------------------
fig = plt.figure(figsize=(3.54, 2.8))
ax = fig.add_subplot(111, projection='3d')

sc = ax.scatter(X, Y, Z, c=T, cmap=_cmap, s=20, alpha=0.9, edgecolors='k', linewidths=0.3)
cb = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.8)
cb.set_label('T')

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_box_aspect((1, 1, 0.7))
ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
ax.zaxis.set_major_locator(MaxNLocator(nbins=4))
ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax.zaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax.view_init(elev=22, azim=-60)

plt.tight_layout()
fig.savefig('3D_scatter.png', bbox_inches='tight')
plt.show()

# ------------------------------
# 3D 曲面拟合图（optional）
# 使用网格绘制曲面（适用于数据分布较规整的情况）
# ------------------------------
from scipy.interpolate import griddata

# 网格分布
grid_x, grid_y = np.mgrid[0:1:80j, 0:1:80j]
points = np.vstack((X, Y)).T
values = T

# 插值成曲面（用 X, Y → T）
grid_t = griddata(points, values, (grid_x, grid_y), method='cubic')
grid_t = np.ma.masked_invalid(grid_t)

fig = plt.figure(figsize=(3.54, 2.8))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(grid_x, grid_y, grid_t, cmap=_cmap, rstride=1, cstride=1, linewidth=0, antialiased=True)
cb = fig.colorbar(surf, ax=ax, pad=0.02, shrink=0.8)
cb.set_label('T')

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('T')
ax.set_box_aspect((1, 1, 0.7))
ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
ax.zaxis.set_major_locator(MaxNLocator(nbins=4))
ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax.zaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax.view_init(elev=30, azim=-45)

plt.tight_layout()
fig.savefig('3D_surface.png', bbox_inches='tight')
plt.show()
