# Emmanuel Villegas, Akira Vidal, Isabel Cristina Restrepo
import numpy as np          # Para operaciones matriciales y trigonometría
import pandas as pd         # Para cargar los archivos CSV del IMU y ground truth
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ========== ROTACIONES ELEMENTALES ==========
# Estas funciones las traemos del trabajo anterior. Cada una genera la matriz
# de rotación pura alrededor de su eje respectivo, dado un ángulo en radianes.

def rotation_x(phi):
    # Rotación alrededor del eje X (roll)
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[1, 0, 0],
                     [0, c, s],
                     [0, -s, c]])

def rotation_y(theta):
    # Rotación alrededor del eje Y (pitch)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, -s],
                     [0, 1, 0],
                     [s, 0, c]])

def rotation_z(psi):
    # Rotación alrededor del eje Z (yaw)
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, s, 0],
                     [-s, c, 0],
                     [0, 0, 1]])

def dcm_body_to_ned(phi, theta, psi):
    """
    Construye la DCM (Direction Cosine Matrix) que transforma un vector
    expresado en el frame del cuerpo (body) al frame NED (North-East-Down).
    Se aplica la secuencia de rotaciones Z → Y → X (convención aeronáutica).
    """
    return rotation_x(phi).T @ rotation_y(theta).T @ rotation_z(psi).T


# ========== CINEMÁTICA DE ACTITUD: MATRIZ H ==========
# El giroscopio mide las tasas angulares p, q, r en el frame del cuerpo.
# Pero esos valores NO son directamente las derivadas de los ángulos de Euler
# (φ̇, θ̇, ψ̇), porque los ejes del cuerpo están rotados respecto al NED.
# La matriz H hace esa conversión: [φ̇, θ̇, ψ̇]ᵀ = H(φ,θ) · [p, q, r]ᵀ

def attitude_kinematics_matrix(phi, theta):
    """
    Calcula la matriz cinemática H para los ángulos de Euler dados.
    Solo depende de phi y theta (no de psi), porque la singularidad
    ocurre cuando theta = ±90° (gimbal lock).
    """
    return np.array([
        [1,  np.sin(phi) * np.tan(theta),  np.cos(phi) * np.tan(theta)],
        [0,  np.cos(phi),                 -np.sin(phi)                 ],
        [0,  np.sin(phi) / np.cos(theta),  np.cos(phi) / np.cos(theta) ]
    ])


# ========== INTEGRACIÓN DE ACTITUD (AHRS) ==========
# Con la matriz H podemos calcular cuánto cambian los ángulos en cada paso
# de tiempo dt. Usamos integración de Euler hacia adelante: el ángulo nuevo
# es el ángulo anterior más la derivada multiplicada por dt.

def integrate_attitude(p, q, r, phi_0, theta_0, psi_0, dt):
    """
    Integra las tasas angulares del giroscopio para estimar la actitud
    del dron en cada instante de tiempo.

    Entradas:
        p, q, r   : arrays de tasas angulares en body frame [rad/s]
        phi_0, theta_0, psi_0 : condiciones iniciales de actitud [rad]
        dt        : paso de tiempo [s]

    Salidas:
        phi, theta, psi : arrays de ángulos de Euler a lo largo del tiempo [rad]
    """
    n = len(p)

    # Reservamos espacio para guardar los ángulos en cada instante
    phi   = np.zeros(n)
    theta = np.zeros(n)
    psi   = np.zeros(n)

    # Condiciones iniciales (generalmente el dron arranca nivelado = 0)
    phi[0]   = phi_0
    theta[0] = theta_0
    psi[0]   = psi_0

    # Avanzamos paso a paso usando los ángulos del instante anterior
    for i in range(1, n):
        H = attitude_kinematics_matrix(phi[i-1], theta[i-1])

        # Multiplicamos H por el vector [p, q, r] para obtener las derivadas
        euler_rates = H @ np.array([p[i-1], q[i-1], r[i-1]])

        # Integramos: ángulo nuevo = ángulo anterior + derivada × dt
        phi[i]   = phi[i-1]   + euler_rates[0] * dt
        theta[i] = theta[i-1] + euler_rates[1] * dt
        psi[i]   = psi[i-1]   + euler_rates[2] * dt

    return phi, theta, psi


# ========== INTEGRACIÓN DE NAVEGACIÓN (INS) ==========
# Con la actitud estimada podemos pasar las aceleraciones del acelerómetro
# (que están en body frame) al frame NED. Luego restamos la gravedad,
# porque el acelerómetro la mide como si fuera una aceleración real.
# Finalmente integramos dos veces: aceleración → velocidad → posición.

def integrate_navigation(ax, ay, az, phi, theta, psi, dt):
    """
    Estima la posición del dron integrando las aceleraciones del IMU.

    Entradas:
        ax, ay, az : aceleraciones en body frame [m/s²] (incluyen gravedad)
        phi, theta, psi : actitud estimada en cada instante [rad]
        dt         : paso de tiempo [s]

    Salidas:
        px, py, pz : posición estimada en NED frame [m]
    """
    n = len(ax)
    g = 9.81  # Aceleración gravitacional [m/s²]

    # Arrays para velocidad y posición (condiciones iniciales = 0)
    vx, vy, vz = np.zeros(n), np.zeros(n), np.zeros(n)
    px, py, pz = np.zeros(n), np.zeros(n), np.zeros(n)

    for i in range(1, n):
        # Paso 1: rotar aceleraciones de body frame a NED frame
        C      = dcm_body_to_ned(phi[i-1], theta[i-1], psi[i-1])
        a_body = np.array([ax[i-1], ay[i-1], az[i-1]])
        a_ned  = C @ a_body

        # Paso 2: restar gravedad. En NED la gravedad apunta en +Z,
        # así que eliminamos esa componente para quedarnos solo con
        # la aceleración real del movimiento.
        a_ned[2] -= g

        # Paso 3: integrar aceleración → velocidad
        vx[i] = vx[i-1] + a_ned[0] * dt
        vy[i] = vy[i-1] + a_ned[1] * dt
        vz[i] = vz[i-1] + a_ned[2] * dt

        # Paso 4: integrar velocidad → posición
        px[i] = px[i-1] + vx[i-1] * dt
        py[i] = py[i-1] + vy[i-1] * dt
        pz[i] = pz[i-1] + vz[i-1] * dt

    return px, py, pz


# ========== CARGA DE DATOS ==========

def load_imu_data(filename):
    """Carga el log del IMU (giroscopio + acelerómetro) desde un CSV."""
    return pd.read_csv(filename)

def load_ground_truth(filename):
    """Carga la posición real del dron (ground truth) desde un CSV."""
    return pd.read_csv(filename)


# ========== MAIN ==========

if __name__ == "__main__":

    # Cargamos los datos del IMU y el ground truth
    imu = load_imu_data("C:/Emmanuel Villegas Sanchez/Universidad/Dinámica de vuelo/Segundo_trabajo/tello_imu_example.csv")
    gt  = load_ground_truth("C:/Emmanuel Villegas Sanchez/Universidad/Dinámica de vuelo/Segundo_trabajo/tello_ground_truth.csv")

    print("Datos IMU cargados:", imu.shape)

    # Extraemos cada columna como array de numpy
    time = imu["time_s"].values
    p    = imu["gyro_p_rad_s"].values
    q    = imu["gyro_q_rad_s"].values
    r    = imu["gyro_r_rad_s"].values
    ax   = imu["accel_x_m_s2"].values
    ay   = imu["accel_y_m_s2"].values
    az   = imu["accel_z_m_s2"].values
    dt   = time[1] - time[0]  # Paso de tiempo = 0.02 s

    # Verificación rápida: con phi=0 y theta=0, H debe ser la identidad
    H = attitude_kinematics_matrix(0, 0)
    print("\nMatriz H en phi=0, theta=0 (debe ser identidad):")
    print(H)

    # ── ACTITUD ─────────────────────────────────────────────────────────
    # Integramos las tasas angulares para obtener los ángulos de Euler.
    # Partimos de actitud cero (dron nivelado al inicio).
    phi, theta, psi = integrate_attitude(p, q, r, 0, 0, 0, dt)

    # Convertimos a grados para las gráficas
    phi_deg   = np.degrees(phi)
    theta_deg = np.degrees(theta)
    psi_deg   = np.degrees(psi)

    # ── NAVEGACIÓN ───────────────────────────────────────────────────────
    # Con la actitud ya calculada, estimamos la posición del dron.
    px, py, pz = integrate_navigation(ax, ay, az, phi, theta, psi, dt)

    # Ground truth (posición real medida externamente)
    gt_x = gt["gt_pos_x_m"].values
    gt_y = gt["gt_pos_y_m"].values
    gt_z = gt["gt_pos_z_m"].values

    # ── FIGURA 1: Ángulos de Euler vs tiempo ────────────────────────────
    # Muestra cómo evoluciona la actitud del dron durante los 60 segundos
    # de vuelo. Se pueden identificar las fases: giro, ascenso y descenso.
    fig1, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(time, phi_deg, color='blue')
    axes[0].set_ylabel("φ - Roll [°]")
    axes[0].grid(True)

    axes[1].plot(time, theta_deg, color='red')
    axes[1].set_ylabel("θ - Pitch [°]")
    axes[1].grid(True)

    axes[2].plot(time, psi_deg, color='green')
    axes[2].set_ylabel("ψ - Yaw [°]")
    axes[2].set_xlabel("Tiempo [s]")
    axes[2].grid(True)

    plt.suptitle("Ángulos de Euler - AHRS")
    plt.tight_layout()
    plt.savefig("euler_angles.png", dpi=150)

    # ── FIGURA 2: Trayectoria 3D ─────────────────────────────────────────
    # Comparamos la trayectoria estimada por el IMU con el ground truth.
    # La gran diferencia entre ambas ilustra el problema del gyro drift:
    # los errores pequeños en la integración se acumulan con el tiempo
    # hasta producir estimaciones completamente incorrectas de la posición.
    fig2 = plt.figure(figsize=(10, 7))
    ax3  = fig2.add_subplot(111, projection='3d')

    # Usamos -pz y -gt_z para que la altura positiva apunte hacia arriba
    ax3.plot(px, py, -pz, label='Estimado (IMU)', color='blue')
    ax3.plot(gt_x, gt_y, -gt_z, label='Ground Truth', color='green', linestyle='--')

    ax3.set_xlabel("X - Norte [m]")
    ax3.set_ylabel("Y - Este [m]")
    ax3.set_zlabel("Z - Altura [m]")
    ax3.set_title("Trayectoria 3D: IMU vs Ground Truth")
    ax3.legend()
    plt.tight_layout()
    plt.savefig("trajectory_3d.png", dpi=150)

    plt.show()  # Muestra las dos figuras al mismo tiempo
    print("\n¡Listo! Gráficas guardadas: euler_angles.png y trajectory_3d.png")