# ### ИМПОРТ БИБЛИОТЕК


import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.sparse import lil_matrix
from scipy.linalg import eigh
from scipy.linalg import eig
from scipy.interpolate import CubicSpline
import math
import pandas as pd

# ### ГЕОМЕТРИЯ И МАТЕРИАЛ


#Ls = 1.8                                     # Длина вала, м
#d = 0.04                                     # Диаметр вала, м
#D = 0.3                                      # Диаметр диска, м
#h = 0.05                                     # Ширина диска, м
z_disk = Ls * 0.2                            # Положение диска вдоль вала, м
#ro = 7800                                    # Плотность материала, кг/м³
#E = 2.1e11                                   # Модуль Юнга, Па

# Геометрические характеристики сечения
A = np.pi * d**2 / 4                         # Площадь сечения, м²
Ix = np.pi * d**4 / 64                       # Момент инерции относительно X, м⁴
Iy = Ix                                      # Момент инерции относительно Y, м⁴
Ip = np.pi * d**4 / 32                       # Полярный момент инерции, м⁴


# ### ПАРАМЕТРЫ ДИСКА


Md = ro * h * np.pi * D**2 / 4               # Масса диска, кг
Jd = Md * D**2 / 16 + Md * h**2 / 12         # Момент инерции диска, кг·м²
Jzz = Md * D**2 / 8

#e = 0.1                                      # Линейный эксцентриситет, м
#gamma = 0                                    # Угловой эксцентриситет, рад


# ### ПАРАМЕТРЫ КОНЕЧНО-ЭЛЕМЕНТНОЙ СЕТКИ


n_elems = 10                                 # Количество конечных элементов
n_nodes = n_elems + 1                        # Количество узлов
n_dofs = 4 * n_nodes                         # Количество степеней свободы
L = Ls / n_elems                             # Длина одного конечного элемента, м
mu = ro * A * Ls / (n_elems * L)             # Распределенная масса конечного элемента, кг/м
#disk_node_idx = 2

# ### ПАРАМЕТРЫ ВРАЩЕНИЯ И УСКОРЕНИЕ СВОБОДНОГО ПАДЕНИЯ


#rpm = 3000                                   # Частота вращения, об/мин
rot_freq_hz = rpm / 60                       # Частота вращения, Гц
Omega = 2 * np.pi * rot_freq_hz              # Угловая скорость, рад/с
#g = 9.80665                                  # Ускорение свободного падения, м/с²

#c_b_l = 1e3  # Н·с/м
#c_b_r = 1e3  # Н·с/м
#k_b_l = 5e7
#k_b_r = 5e7
bearing_nodes = [0, n_nodes - 1]

# ### Проверка соотношения L/d

#print("=" * 50)
#print(f"ПАРАМЕТРЫ МОДЕЛИ")
#print("=" * 50)
#print(f"Количество элементов: {n_elems}, длина элемента: {L:.4f} м")
#print(f"L/d = {L/d:.2f} (рекомендуемый диапазон: 4-5)")
#print(f"Целевое положение диска: {0.2 * Ls:.4f} м (20% длины вала)")
#print(f"Узел диска: {disk_node_idx}, фактическое положение узла: {z_disk:.4f} м")

# ### МАТРИЦА ЖЕСТКОСТИ КОНЕЧНОГО ЭЛЕМЕНТА


def element_stiffness_matrix(E: float, Ix: float, Iy: float, L: float) -> np.ndarray:
    factor = E / L**3
    
    # Изгиб в плоскости YZ (вокруг оси X)
    k_yz = factor * Ix * np.array([
        [12,   -6*L,  -12,   -6*L],
        [-6*L,  4*L**2,  6*L,  2*L**2],
        [-12,    6*L,   12,    6*L],
        [-6*L,  2*L**2,  6*L,  4*L**2]
    ])
    
    # Изгиб в плоскости XZ (вокруг оси Y)
    k_xz = factor * Iy * np.array([
        [12,    6*L,  -12,    6*L],
        [6*L,   4*L**2, -6*L,  2*L**2],
        [-12,   -6*L,   12,   -6*L],
        [6*L,   2*L**2, -6*L,  4*L**2]
    ])
    
    K = np.zeros((8, 8))
    xz_dofs = [0, 3, 4, 7]
    yz_dofs = [1, 2, 5, 6]
    
    K[np.ix_(yz_dofs, yz_dofs)] = k_yz
    K[np.ix_(xz_dofs, xz_dofs)] = k_xz
    
    return K

# ### СБОРКА ГЛОБАЛЬНОЙ МАТРИЦЫ ЖЕСТКОСТИ


def assemble_global_stiffness(K_element: np.ndarray, 
                              node1_idx: int, 
                              node2_idx: int, 
                              K_global: lil_matrix) -> lil_matrix:
    start_idx1 = 4 * node1_idx
    start_idx2 = 4 * node2_idx
    indices = np.array([
        start_idx1, start_idx1 + 1, start_idx1 + 2, start_idx1 + 3,
        start_idx2, start_idx2 + 1, start_idx2 + 2, start_idx2 + 3
    ])
    
    rows, cols = np.meshgrid(indices, indices, indexing='ij')
    K_global[rows, cols] += K_element
    
    return K_global


# Вычисление матрицы жесткости элемента (одинакова для всех элементов)
K_element = element_stiffness_matrix(E, Ix, Iy, L)

# Инициализация и сборка глобальной матрицы жесткости
K_global = lil_matrix((n_dofs, n_dofs))

for e in range(n_elems):
    node1, node2 = e, e + 1
    K_global = assemble_global_stiffness(K_element, node1, node2, K_global)

K = K_global.toarray()
if hasattr(K_global, "toarray"):
    K_global = K_global.toarray()

#print(f"\nГлобальная матрица жесткости: {K.shape}")
#print(f"Макс. отклонение от симметрии: {np.max(np.abs(K - K.T)):.2e}")

# ### МАТРИЦА МАСС КОНЕЧНОГО ЭЛЕМЕНТА


def element_mass_matrix(ro: float, A: float, L: float) -> np.ndarray:
    factor = ro * A * L / 420
    
    M = factor * np.array([
        [156,   0,   0,   22*L,   54,   0,   0,   -13*L],
        [0,  156,   -22*L,   0,   0,   54,   13*L,   0],
        [0,  -22*L,   4*L**2,   0,   0,   -13*L,   -3*L**2,   0],
        [22*L,   0,   0,   4*L**2,   13*L,   0,   0,   -3*L**2],
        [54,   0,   0,   13*L,   156,   0,   0,   -22*L],
        [0,  54,   -13*L,   0,   0,   156,   22*L,   0],
        [0,  13*L,   -3*L**2,   0,   0,   22*L,   4*L**2,   0],
        [-13*L,   0,   0,   -3*L**2,   -22*L,   0,   0,   4*L**2]
    ], dtype=float)
    
    return M

# ### СБОРКА ГЛОБАЛЬНОЙ МАТРИЦЫ МАСС


def assemble_global_mass(M_element: np.ndarray,
                         node1_idx: int,
                         node2_idx: int,
                         M_global: lil_matrix) -> lil_matrix:
    """Сборка 8x8 матрицы массы элемента в глобальную матрицу."""
    start_idx1 = 4 * node1_idx
    start_idx2 = 4 * node2_idx
    indices = np.array([
        start_idx1, start_idx1 + 1, start_idx1 + 2, start_idx1 + 3,
        start_idx2, start_idx2 + 1, start_idx2 + 2, start_idx2 + 3
    ])

    rows, cols = np.meshgrid(indices, indices, indexing='ij')
    M_global[rows, cols] += M_element
    return M_global


# Матрица массы одного конечного элемента
M_element = element_mass_matrix(ro, A, L)

# Инициализация и сборка глобальной матрицы масс
M_global = lil_matrix((n_dofs, n_dofs))

for e in range(n_elems):
    node1, node2 = e, e + 1
    M_global = assemble_global_mass(M_element, node1, node2, M_global)

# Добавление массы и моментов инерции диска в узел disk_node_idx
# Порядок СОС: Ux, Uy, Rx, Ry
disk_node_idx_int = int(np.asarray(disk_node_idx).reshape(-1)[0])
ux = 4 * disk_node_idx_int
uy = ux + 1
rx = ux + 2
ry = ux + 3

M_global[ux, ux] = M_global[ux, ux] + Md
M_global[uy, uy] = M_global[uy, uy] + Md
M_global[rx, rx] = M_global[rx, rx] + Jd
M_global[ry, ry] = M_global[ry, ry] + Jd

if hasattr(M_global, 'toarray'):
    M_global = M_global.toarray()

#print(f"\nГлобальная матрица масс: {M_global.shape}")
#print(f"Проверка ожидаемого размера 44x44: {M_global.shape == (44, 44)}")
#print(f"Макс. отклонение от симметрии M: {np.max(np.abs(M_global - M_global.T)):.2e}")



# ### ПАРАМЕТРЫ ДИСБАЛАНСА И СИЛЫ НАГРУЗКИ


def _to_python_scalar(value):
    """Преобразует скаляр/массив размера 1 из pSeven в Python-скаляр."""
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(f"Ожидалось скалярное значение, получено shape={arr.shape}")
    return arr.reshape(-1)[0].item()


def imbalance_force_vector(n_dofs: int, disk_node_idx: int, M_d: float,
                          e: float, Omega: float, gamma: float,
                          g: float) -> np.ndarray:
    n_dofs_int = int(_to_python_scalar(n_dofs))
    disk_idx = int(_to_python_scalar(disk_node_idx))

    F = np.zeros((n_dofs_int, 1), dtype=float)

    Fx = M_d * e * Omega**2 * np.cos(gamma)
    Fy = M_d * e * Omega**2 * np.sin(gamma) - M_d * g

    base_idx = 4 * disk_idx
    F[base_idx, 0] = Fx      # Ux компонента
    F[base_idx + 1, 0] = Fy  # Uy компонента

    return F


F_imbalance = imbalance_force_vector(n_dofs, disk_node_idx_int, Md, e, Omega, gamma, g)
print(f"\nСила дисбаланса: X={F_imbalance[4*disk_node_idx_int, 0]:.2f} Н, Y={F_imbalance[4*disk_node_idx_int + 1, 0]:.2f} Н")

# ### ГИРОСКОПИЧЕСКАЯ МАТРИЦА


def build_gyroscopic_matrix(n_dofs: int, disks: list) -> np.ndarray:
    G0 = np.zeros((n_dofs, n_dofs))
    
    for disk in disks:
        node = disk['node']
        Jp = disk['Jp']
        
        rx = 4 * node + 2  # Rx
        ry = 4 * node + 3  # Ry
        
        G0[rx, ry] += Jp
        G0[ry, rx] -= Jp
    
    return G0


disks = [{'node': disk_node_idx, 'Jp': Jzz}]
G0 = build_gyroscopic_matrix(n_dofs, disks)
G = Omega * G0

#print(f"\nГироскопическая матрица: {G.shape}")
#print(f"Макс. отклонение от кососимметрии: {np.max(np.abs(G + G.T)):.2e}")

# ### МАТРИЦА ДЕМПФИРОВАНИЯ В ПОДШИПНИКАХ


def build_bearing_damping_matrix(n_nodes: int, n_dofs: int, c_b_l: float, c_b_r: float) -> np.ndarray:
    D_b = np.zeros((n_dofs, n_dofs))
    
    # Первый узел (узел 0)
    D_b[0, 0] = c_b_l   # Ux
    D_b[1, 1] = c_b_l   # Uy
    
    # Последний узел
    last_node = n_nodes - 1
    D_b[4*last_node, 4*last_node] = c_b_r      # Ux
    D_b[4*last_node + 1, 4*last_node + 1] = c_b_r  # Uy
    
    return D_b

D_b = build_bearing_damping_matrix(n_nodes, n_dofs, c_b_l, c_b_r)
#print(f"\nМатрица демпфирования: {D_b.shape}")

# ### ГРАНИЧНЫЕ УСЛОВИЯ И РЕДУКЦИЯ МАТРИЦ


def build_bearing_stiffness_matrix(n_nodes: int, n_dofs: int, k_b_l: float, k_b_r: float) -> np.ndarray:
    K_b = np.zeros((n_dofs, n_dofs))
    
    # Первый узел (узел 0)
    K_b[0, 0] = k_b_l   # Ux
    K_b[1, 1] = k_b_l   # Uy
    
    # Последний узел
    last_node = n_nodes - 1
    K_b[4*last_node, 4*last_node] = k_b_r      # Ux
    K_b[4*last_node + 1, 4*last_node + 1] = k_b_r  # Uy
    
    return K_b

K_b = build_bearing_stiffness_matrix(n_nodes, n_dofs, k_b_l, k_b_r)
K_global = K_global + K_b

fixed_dofs = np.array([], dtype=int)
free_dofs = np.arange(n_dofs)

# Берём подматрицы уже из плотных массивов
Kf = K_global[np.ix_(free_dofs, free_dofs)]
Mf = M_global[np.ix_(free_dofs, free_dofs)]

#print(f"Размерность Kf: {Kf.shape}, Mf: {Mf.shape}")

# ### РЕШЕНИЕ ЗАДАЧИ НА СОБСТВЕННЫЕ ЗНАЧЕНИЯ И ПОСТРОЕНИЕ ФОРМ КОЛЕБАНИЙ


def solve_eigen_and_plot(Kf: np.ndarray, Mf: np.ndarray, 
                         free_dofs: np.ndarray, fixed_dofs: np.ndarray,
                         n_nodes: int, Ls: float,
                         disk_nodes: list, bearing_nodes: list,
                         normalize: bool = True, scale_rot: float = 0.1,
                         show_mode_shapes: bool = True,
                         save_plots: bool = False, out_dir: str = "mode_plots") -> tuple:
    
    # Проверки размерностей
    n_dofs = n_nodes * 4
    if Kf.shape != Mf.shape:
        raise ValueError("Матрицы Kf и Mf должны иметь одинаковую размерность")
    
    print("\n" + "=" * 60)
    print("РЕШЕНИЕ ЗАДАЧИ НА СОБСТВЕННЫЕ ЗНАЧЕНИЯ")
    print("=" * 60)
    
    # Решение обобщенной задачи на собственные значения
    eigvals, eigvecs = eigh(Kf, Mf)
    
    # Обработка собственных значений
    eigvals = np.real(eigvals)
    eigvals[eigvals < 0] = 0.0
    freqs_hz = np.sqrt(eigvals) / (2.0 * np.pi)
    freqs_rpm = freqs_hz * 60
    
    # Сортировка по частоте
    sorted_idx = np.argsort(freqs_hz)
    freqs_hz = freqs_hz[sorted_idx]
    eigvecs = eigvecs[:, sorted_idx]
    
    # Выбор уникальных мод (каждая вторая)
    unique_idx = np.arange(0, len(freqs_hz), 2)    
    n_unique = len(unique_idx)
    freqs_unique = freqs_hz[unique_idx]
    rpm_unique = freqs_rpm[unique_idx]
    
    print(f"Всего собственных частот: {len(freqs_hz)}")
    print(f"Уникальных собственных частот: {n_unique}")
    
    node_numbers = np.arange(n_nodes)           # Массив номеров узлов
    z_coords = np.linspace(0.0, Ls, n_nodes)

    # Восстановление полных форм колебаний
    full_modes = np.zeros((n_dofs, n_unique))
    
    for i, idx in enumerate(unique_idx):
        phi_free = eigvecs[:, idx]
        phi_full = np.zeros(n_dofs)
        phi_full[free_dofs] = np.real(phi_free)
        phi_full[fixed_dofs] = 0.0
        full_modes[:, i] = phi_full
    
    # Построение графиков
    if show_mode_shapes and save_plots:
        import os
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)
    
    if show_mode_shapes:
        print("\nПОСТРОЕНИЕ ФОРМ КОЛЕБАНИЙ")
        print("-" * 40)
    
    for i in range(n_unique):
        if not show_mode_shapes:
            continue
        # Извлечение компонент для текущей моды
        phi_full = full_modes[:, i]
        Ux = phi_full[0::4]
        Uy = phi_full[1::4]
        U_amp = np.sqrt(Ux**2 + Uy**2)

        # Нормировка по выбранной величине (|U|)
        if normalize:
            max_U_amp = np.max(U_amp)
            if max_U_amp == 0:
                max_U_amp = 1.0
            Ux_norm = Ux / max_U_amp
            Uy_norm = Uy / max_U_amp
            U_amp_norm = U_amp / max_U_amp
        else:
            Ux_norm = Ux
            Uy_norm = Uy
            U_amp_norm = U_amp
        
        # Интерполяция сплайнами
        cs_Ux = CubicSpline(z_coords, Ux_norm)
        cs_Uy = CubicSpline(z_coords, Uy_norm)
        cs_U_amp = CubicSpline(z_coords, U_amp_norm)
        
        z_fine = np.linspace(0.0, Ls, 200)
        node_fine = np.linspace(0, n_nodes-1, 200)       # Для гладкого графика по номерам узлов
        
        # Создание графика
        fig, ax = plt.subplots(figsize=(8, 4))

        # Отррисовка вала в исходном положении
        ax.axhline(0, color='black', linestyle='-', linewidth=1)
        ax.axhline(y=0, color='gray', linewidth=8, alpha=0.3, zorder=1)
        
        # График формы колебаний (по номерам узлов):
        ax.plot(node_fine, cs_Ux(z_fine), '-', color='royalblue', linewidth=1.4, zorder=3)
        ax.plot(node_fine, cs_Uy(z_fine), '-', color='royalblue', linewidth=1.4, zorder=3)
        
        # Отрисовка узлов
        ax.plot(node_numbers, Ux_norm, 'o', color='royalblue', markersize=8,
                markeredgecolor='royalblue', markeredgewidth=1, alpha=0.8, zorder=4)
        ax.plot(node_numbers, Uy_norm, 'o', color='royalblue', markersize=8,
                markeredgecolor='royalblue', markeredgewidth=1, alpha=0.8, zorder=4)
        
        # Настройка осей
        ax.set_xlabel('Номер узла', fontsize=11)
        ax.set_ylabel('Нормированные амплитуды', fontsize=11) 
        ax.set_title(f"Мода {i+1} — {freqs_unique[i]:.2f} Гц ({rpm_unique[i]:.0f} об/мин)", 
                    fontsize=12, fontweight='bold')
        
        # Сетка, привязанная к номерам узлов
        ax.set_xticks(np.arange(0, n_nodes))
        ax.set_xticklabels(np.arange(0, n_nodes))
        ax.grid(True, alpha=0.4, linestyle='--', linewidth=0.7)
        
        # Установка пределов по X для корректного отображения
        ax.set_xlim(-0.5, n_nodes - 0.5)
        
        # Автоматическое определение пределов по Y
        y_max = np.max(np.abs(np.concatenate([Ux_norm, Uy_norm, U_amp_norm]))) * 1.2
        if y_max == 0:
            y_max = 1.0
        ax.set_ylim(-y_max, y_max)
        
        # Вертикальные линии для диска и подшипников
        for node in disk_nodes:
            if node < n_nodes:
                ax.axvline(x=node, color='red', linestyle='-', 
                          linewidth=2, alpha=0.6, label='Диск' if node == disk_nodes[0] else "")
        
        for node in bearing_nodes:
            if node < n_nodes:
                ax.axvline(x=node, color='green', linestyle='--', 
                          linewidth=1, alpha=0.6, label='Подшипник' if node == bearing_nodes[0] else "")
                
         # Легенда для первой моды
        if i == 0 and (disk_nodes or bearing_nodes):
        
            ax.legend(loc='upper right', fontsize=9)
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig(os.path.join(out_dir, f"mode_{i+1:02d}.png"), dpi=200, bbox_inches='tight')
        
        plt.show()
        plt.close(fig)
    
    # Вывод таблицы частот
    print("\nСОБСТВЕННЫЕ ЧАСТОТЫ:")
    print("-" * 60)
    print(f"{'Мода':^6} {'Частота, Гц':^12} {'Частота, об/мин':^15}")
    print("-" * 60)
    
    for i in range(min(n_unique, 12)):
        print(f" {i+1:4d}    {freqs_unique[i]:10.2f}     {rpm_unique[i]:12.2f}")
    
    if n_unique > 12:
        print(f"  ... и еще {n_unique - 12} мод")
    
    print("=" * 60)
    if not show_mode_shapes:
        print("\nФормы колебаний не выводились (show_mode_shapes=False)")
    
    return freqs_hz, full_modes


# Запуск решения
freqs, modes = solve_eigen_and_plot(Kf, Mf, free_dofs, fixed_dofs,
                                    n_nodes, Ls,
                                    disk_nodes=[disk_node_idx_int],
                                    bearing_nodes=bearing_nodes,
                                    normalize=True, scale_rot=0.1,
                                    show_mode_shapes=False,
                                    save_plots=False)

print(f"Получено {len(freqs)} собственных частот")

# ### ПОСТРОЕНИЕ ДИАГРАММЫ КЭМПБЕЛЛА


def qep_eigenfrequencies(M: np.ndarray, C: np.ndarray, K: np.ndarray, n_modes: int = 8) -> np.ndarray:
    """Решение квадратичной задачи: (λ²M + λC + K)φ = 0.
    Возвращает первые n_modes положительных частот (Гц).
    """
    n = M.shape[0]
    Z = np.zeros((n, n))
    I = np.eye(n)

    # Линеаризация QEP в обобщенную задачу A z = λ B z
    A = np.block([
        [Z, I],
        [-K, -C]
    ])
    B = np.block([
        [I, Z],
        [Z, M]
    ])

    lam, _ = eig(A, B)
    lam = lam[np.isfinite(lam)]

    # Для колебательных мод используем ветвь с Im(λ) > 0
    lam_pos = lam[np.imag(lam) > 1e-7]
    freqs = np.imag(lam_pos) / (2 * np.pi)
    freqs = np.real(freqs[freqs > 0])
    freqs = np.sort(freqs)

    if len(freqs) < n_modes:
        out = np.full(n_modes, np.nan)
        out[:len(freqs)] = freqs
        return out

    return freqs[:n_modes]


def find_mode_order_intersections(freq_grid_hz: np.ndarray, mode_map: np.ndarray, n_orders: int = 4) -> pd.DataFrame:
    """Поиск пересечений мод и порядков возбуждения методом линейной интерполяции."""
    intersections = []

    for mode_idx in range(mode_map.shape[0]):
        f_mode = mode_map[mode_idx, :]

        for order in range(1, n_orders + 1):
            f_order = order * freq_grid_hz
            diff = f_mode - f_order

            for j in range(len(freq_grid_hz) - 1):
                d1, d2 = diff[j], diff[j + 1]
                if np.isnan(d1) or np.isnan(d2):
                    continue

                # Попадание точно в узел сетки
                if np.isclose(d1, 0.0, atol=1e-10):
                    intersections.append({
                        'mode': mode_idx + 1,
                        'order': order,
                        'spin_hz': float(freq_grid_hz[j]),
                        'freq_hz': float(f_mode[j])
                    })
                    continue

                # Смена знака на интервале => есть пересечение
                if d1 * d2 < 0:
                    t = d1 / (d1 - d2)
                    freq_cross = freq_grid_hz[j] + t * (freq_grid_hz[j + 1] - freq_grid_hz[j])
                    f_cross = f_mode[j] + t * (f_mode[j + 1] - f_mode[j])
                    intersections.append({
                        'mode': (mode_idx + 1)//2,
                        'order': order,
                        'spin_hz': float(freq_cross),
                        'freq_hz': float(f_cross)
                    })

    if len(intersections) == 0:
        return pd.DataFrame(columns=['mode', 'order', 'spin_hz', 'freq_hz'])

    df = pd.DataFrame(intersections)
    df = df.sort_values(['spin_hz', 'mode', 'order']).reset_index(drop=True)
    return df


def build_campbell_qep(Mf: np.ndarray, Kf: np.ndarray, G0f: np.ndarray,
                        spin_hz_min: float = 0, spin_hz_max: float = 200, n_points: int = 80,
                        n_modes: int = 8, n_orders: int = 4, show_intersections: bool = True,
                        mark_even_only: bool = True,
                        show_campbell_plot: bool = True):
    freq_grid_hz = np.linspace(spin_hz_min, spin_hz_max, n_points)
    mode_map = np.full((n_modes, n_points), np.nan)

    for j, spin_hz in enumerate(freq_grid_hz):
        Omega = 2 * np.pi * spin_hz
        C = Omega * G0f
        mode_map[:, j] = qep_eigenfrequencies(Mf, C, Kf, n_modes=n_modes)

    intersections_df = find_mode_order_intersections(freq_grid_hz, mode_map, n_orders=n_orders)
    marked_intersections_df = intersections_df.iloc[1::2].reset_index(drop=True) if mark_even_only else intersections_df

    if show_campbell_plot:
        plt.figure(figsize=(10, 6))

        # Модальные ветви: нечётные — сплошные, чётные — пунктир
        for i in range(n_modes):
            linestyle = '--' if (i + 1) % 2 == 1 else '-'
            plt.plot(freq_grid_hz, mode_map[i, :], color='royalblue', linewidth=2, linestyle=linestyle)

        # Линии порядков возбуждения (kX)
        for k in range(1, n_orders + 1):
            plt.plot(freq_grid_hz, k * freq_grid_hz, '--', color='darkorange', linewidth=1.2)

        # Маркеры пересечений
        if show_intersections and not marked_intersections_df.empty:
            plt.scatter(marked_intersections_df['spin_hz'], marked_intersections_df['freq_hz'],
                        c='black', s=35, marker='o')

        plt.xlim([0, 200])
        plt.ylim([0, 200])
        plt.title('Диаграмма Кэмпбелла')
        plt.xlabel('Частота вращения, Гц')
        plt.ylabel('Собственная частота, Гц')
        plt.grid(True, alpha=0.35)

        legend_handles = [
            Line2D([0], [0], color='royalblue', lw=2, linestyle='-', label='forward'),
            Line2D([0], [0], color='royalblue', lw=2, linestyle='--', label='backward'),
            Line2D([0], [0], color='darkorange', lw=1.2, linestyle='--', label=f'f = $\Omega$'),
            Line2D([0], [0], marker='o', color='black', markerfacecolor='black',
                   markersize=6, linestyle='None', label='Пересечения')
        ]

        plt.legend(handles=legend_handles, frameon=True, fontsize=9, ncol=1)

        plt.tight_layout()
        plt.show()

    mode_numbers = np.arange(1, n_modes + 1)
    even_mode_mask = (mode_numbers % 2 == 0)
    omega0_table = pd.DataFrame({
        'Мода': mode_numbers[even_mode_mask]//2,
        'Частота, Гц': mode_map[even_mode_mask, 0]
    })
    print('Собственные частоты четных мод при Ω = 0:')
    print(omega0_table.round({'Собственная частота при Ω = 0, Гц': 3}).to_string(index=False))

    if marked_intersections_df.empty:
        print('Пересечения мод с порядками возбуждения не обнаружены на заданной сетке скоростей.')
    else:
        print('Найденные пересечения (критические скорости):')
        print(marked_intersections_df.round({'spin_hz': 3, 'freq_hz': 3}).to_string(index=False))

    return freq_grid_hz, mode_map, marked_intersections_df


# Подготовка редуцированных матриц
G0f = G0[np.ix_(free_dofs, free_dofs)]
spin_freq_grid_hz, campbell_modes, campbell_intersections = build_campbell_qep(
    Mf=Mf,
    Kf=Kf,
    G0f=G0f,
    spin_hz_min=0,
    spin_hz_max=400,
    n_points=110,
    n_modes=6,
    n_orders=1,
    show_intersections=True,
    mark_even_only=True,
    show_campbell_plot=False)

# Ординаты (freq_hz) первых трёх точек пересечения
inter_1 = campbell_intersections['freq_hz'].iloc[0] if len(campbell_intersections) > 0 else np.nan
inter_2 = campbell_intersections['freq_hz'].iloc[1] if len(campbell_intersections) > 1 else np.nan
inter_3 = campbell_intersections['freq_hz'].iloc[2] if len(campbell_intersections) > 2 else np.nan
#print(inter_1)
#print(inter_2)
#print(inter_3)