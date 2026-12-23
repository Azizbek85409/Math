import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ==========================================
# 1. ПАРАМЕТРЫ МАНИПУЛЯТОРА И СИМУЛЯЦИИ
# ==========================================
m1, m2 = 2.0, 1.5      # Массы звеньев (кг)
l1, l2 = 1.0, 0.8      # Длины звеньев (м)
g = 9.81               # Ускорение свободного падения (м/с^2)

# Начальное состояние: [q1, q2, dq1, dq2] (опущен вниз)
q_init = np.array([-np.pi / 2, 0.0, 0.0, 0.0])

# Целевая точка в декартовых координатах (x, y)
target_xy = np.array([1.2, 0.8])

# Коэффициенты ПД-регулятора
Kp = np.diag([120.0, 80.0])
Kd = np.diag([25.0, 15.0])

# Время симуляции
t_span = (0, 5.0)
t_eval = np.linspace(0, 5.0, 250)


# ==========================================
# 2. КИНЕМАТИКА (ПРЯМАЯ И ОБРАТНАЯ)
# ==========================================
def forward_kinematics(q1, q2):
    """Возвращает координаты локтя (x1, y1) и схвата (x2, y2)"""
    x1 = l1 * np.cos(q1)
    y1 = l1 * np.sin(q1)
    x2 = x1 + l2 * np.cos(q1 + q2)
    y2 = y1 + l2 * np.sin(q1 + q2)
    return (x1, y1), (x2, y2)


def inverse_kinematics(x, y, elbow_up=False):
    """Вычисляет целевые углы q1, q2 для точки (x, y)"""
    r2 = x**2 + y**2
    cos_q2 = (r2 - l1**2 - l2**2) / (2 * l1 * l2)
    
    # Проверка достижимости точки
    if np.abs(cos_q2) > 1.0:
        raise ValueError("Целевая точка находится вне рабочей зоны манипулятора!")
        
    sin_q2 = np.sqrt(1 - cos_q2**2)
    if elbow_up:
        sin_q2 = -sin_q2
        
    q2 = np.arctan2(sin_q2, cos_q2)
    q1 = np.arctan2(y, x) - np.arctan2(l2 * sin_q2, l1 + l2 * cos_q2)
    return np.array([q1, q2])


# Находим целевые углы
q_target = inverse_kinematics(target_xy[0], target_xy[1], elbow_up=False)
print(f"Целевые углы (град): q1 = {np.degrees(q_target[0]):.2f}, q2 = {np.degrees(q_target[1]):.2f}")


# ==========================================
# 3. ДИНАМИКА И СИСТЕМА УПРАВЛЕНИЯ
# ==========================================
def get_dynamics_matrices(q, dq):
    q1, q2 = q
    dq1, dq2 = dq
    
    # Матрица инерции M(q)
    M11 = (m1 + m2) * l1**2 + m2 * l2**2 + 2 * m2 * l1 * l2 * np.cos(q2)
    M12 = m2 * l2**2 + m2 * l1 * l2 * np.cos(q2)
    M22 = m2 * l2**2
    M = np.array([[M11, M12],
                  [M12, M22]])
    
    # Матрица Кориолиса C(q, dq)
    h = -m2 * l1 * l2 * np.sin(q2)
    C = np.array([[h * dq2, h * (dq1 + dq2)],
                  [-h * dq1, 0.0]])
    
    # Вектор гравитации G(q)
    G1 = (m1 + m2) * g * l1 * np.cos(q1) + m2 * g * l2 * np.cos(q1 + q2)
    G2 = m2 * g * l2 * np.cos(q1 + q2)
    G = np.array([G1, G2])
    
    return M, C, G


def controller(q, dq):
    """ПД-регулятор с компенсацией гравитации"""
    error = q_target - q
    d_error = -dq  # Желаемая скорость равна 0
    _, _, G = get_dynamics_matrices(q, dq)
    tau = Kp @ error + Kd @ d_error + G
    return tau


def manipulator_ode(t, state):
    """Правая часть системы ОДУ: d(state)/dt"""
    q = state[:2]
    dq = state[2:]
    
    M, C, G = get_dynamics_matrices(q, dq)
    tau = controller(q, dq)
    
    # Уравнение движения: ddq = M^(-1) * (tau - C*dq - G)
    ddq = np.linalg.solve(M, tau - C @ dq - G)
    return np.concatenate([dq, ddq])


# Численное интегрирование
sol = solve_ivp(manipulator_ode, t_span, q_init, t_eval=t_eval, method='RK45')

# Расчет моментов для построения графиков
taus = np.array([controller(sol.y[:2, i], sol.y[2:, i]) for i in range(len(sol.t))])


# ==========================================
# 4. ПОСТРОЕНИЕ ГРАФИКОВ И АНИМАЦИИ
# ==========================================
fig = plt.figure(figsize=(12, 5))

# График 1: Анимация движения
ax1 = fig.add_subplot(121)
max_reach = l1 + l2 + 0.2
ax1.set_xlim(-max_reach, max_reach)
ax1.set_ylim(-max_reach, max_reach)
ax1.set_aspect('equal')
ax1.grid(True)
ax1.set_title("Движение манипулятора")
ax1.set_xlabel("X (м)")
ax1.set_ylabel("Y (м)")

# Отрисовка целевой точки
ax1.plot(target_xy[0], target_xy[1], 'rx', markersize=10, markeredgewidth=2, label="Цель")
line, = ax1.plot([], [], 'o-', lw=4, markersize=8, color='#1f77b4', label="Звенья")
trace, = ax1.plot([], [], '--', lw=1, color='gray', alpha=0.7, label="Траектория")
ax1.legend()

trace_x, trace_y = [], []

def update(frame):
    q1, q2 = sol.y[0, frame], sol.y[1, frame]
    (x1, y1), (x2, y2) = forward_kinematics(q1, q2)
    
    line.set_data([0, x1, x2], [0, y1, y2])
    
    if frame == 0:
        trace_x.clear()
        trace_y.clear()
    trace_x.append(x2)
    trace_y.append(y2)
    trace.set_data(trace_x, trace_y)
    return line, trace

ani = FuncAnimation(fig, update, frames=len(sol.t), interval=20, blit=True)

# График 2: Переходные процессы по углам
ax2 = fig.add_subplot(222)
ax2.plot(sol.t, np.degrees(sol.y[0]), label="q1 (факт)")
ax2.plot(sol.t, np.degrees(sol.y[1]), label="q2 (факт)")
ax2.axhline(np.degrees(q_target[0]), color='C0', linestyle='--', alpha=0.6, label="q1 (цель)")
ax2.axhline(np.degrees(q_target[1]), color='C1', linestyle='--', alpha=0.6, label="q2 (цель)")
ax2.set_title("Углы поворота звеньев")
ax2.set_ylabel("Угол (град)")
ax2.grid(True)
ax2.legend(loc="right", fontsize=8)

# График 3: Управляющие моменты
ax3 = fig.add_subplot(224)
ax3.plot(sol.t, taus[:, 0], label="Момент τ1")
ax3.plot(sol.t, taus[:, 1], label="Момент τ2")
ax3.set_title("Управляющие моменты в приводах")
ax3.set_xlabel("Время (с)")
ax3.set_ylabel("Момент (Н·м)")
ax3.grid(True)
ax3.legend(loc="right", fontsize=8)


plt.tight_layout()
plt.show()
