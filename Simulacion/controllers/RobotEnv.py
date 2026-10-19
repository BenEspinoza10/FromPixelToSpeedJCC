import math
import os
import gymnasium as gym  # Gymnasium es el estándar actual de Gym
from gymnasium import spaces
import sys
sys.path.append(r"C:\Program Files\Webots\lib\controller\python")
from controller import Supervisor  # Se usa siempre Supervisor, por lo que Robot no es necesario
import numpy as np
import pandas as pd
import cv2

class RobotEnv(gym.Env):
    metadata = {'render_modes': ['human'], 'render_fps': 30}  # Opcional

    def __init__(self, node_name="Velocista0",
                 finish_name="FINISH_POINT",
                 track_points_name="PistaNormal.xlsx",
                 track_points_tolerance=90,
                 total_sensors=10,
                 umbral=600,
                 base_speed=30.0,
                 max_action_value=1.0,
                 max_episode_steps=20000,
                 log=False,
                 alg_name='',
                 port=None,
                 is_pid = False,
                 normalization_pid = 10,
                 normalization_error = 1,
                 use_binarized_camera=True):
        """
        Entorno de Gymnasium para un robot seguidor de línea simulado en Webots.

        Parámetros:
            node_name (str): DEF del nodo del robot en Webots.
            finish_name (str): DEF del nodo que marca la meta.
            track_points_name (str | None): Excel con los puntos (x, y) de la pista.
            track_points_tolerance (int): Puntos mínimos recorridos para que una vuelta sea válida.
            total_sensors (int): Cantidad de sensores IR.
            umbral (float): Valor bajo el cual un sensor IR detecta la línea.
            base_speed (float): Velocidad base de los motores.
            max_action_value (float): Valor máximo de cada acción (modo directo).
            max_episode_steps (int): Pasos máximos antes de truncar el episodio.
            log (bool): Si se registran recompensas, duraciones y tiempos por episodio.
            alg_name (str): Nombre del algoritmo, usado al guardar los datos.
            port (int | None): Puerto del controlador externo de Webots.
            is_pid (bool): Si la acción son ganancias PID (True) o velocidades de motor (False).
            normalization_pid (float): Factor de normalización de las ganancias PID.
            normalization_error (float): Factor de normalización del error.
            use_binarized_camera (bool): Si la cámara entrega imagen binarizada (True) o en escala de grises (False).
        """
        super().__init__()

        self.use_binarized_camera = use_binarized_camera
        self.is_pid = is_pid
        if port is not None:
            os.environ['WEBOTS_CONTROLLER_URL'] = f'tcp://localhost:{port}'
        if track_points_name is not None:
            df = pd.read_excel(track_points_name)
            self.track_points = list(df.itertuples(index=False, name=None))
        else:
            self.track_points = []
        self.track_points_tolerance = track_points_tolerance
        self.robot = Supervisor()
        self.timestep = int(self.robot.getBasicTimeStep()) * 1
        self.node_name = node_name
        self.finish_name = finish_name
        self.total_sensors = total_sensors
        self.umbral = umbral
        self.max_action_value = max_action_value
        if max_episode_steps is None:
            self.max_episode_steps = float('inf')  # No hay límite de pasos
        else:
            self.max_episode_steps = max_episode_steps
        self.base_speed = base_speed

        # --- Inicialización de dispositivos del robot ---
        self.robot_node = self.robot.getFromDef(self.node_name)
        if not self.robot_node:
            raise ValueError(f"No se encontró el nodo del robot con DEF: {self.node_name}")

        self.left_motor = self.robot.getDevice('MotorIzq')
        if not self.left_motor:
            raise ValueError(f"No se encontró el nodo del motor izquierdo con DEF: MotorIzq")
        self.right_motor = self.robot.getDevice('MotorDer')
        if not self.right_motor:
            raise ValueError(f"No se encontró el nodo del motor derecho con DEF: MotorDer")

        self.camera = self.robot.getDevice("camara")
        if not self.camera:
            raise ValueError(f"No se encontró la cámara con DEF: camara")
        self.camera.enable(self.timestep)

        self.ir_sensors = [self.robot.getDevice(f'ir{i}') for i in range(self.total_sensors)]
        for sensor in self.ir_sensors:
            sensor.enable(self.timestep)

        # --- Espacio de acciones ---
        if self.is_pid:
            # Acción = ganancias (Kp, Ki, Kd)
            self.action_space = spaces.Box(
                low=0,
                high=10,
                shape=(3,),
                dtype=np.float32
            )
        else:
            # Acción = multiplicadores de velocidad (izquierdo, derecho)
            self.action_space = spaces.Box(
                low=0,
                high=self.max_action_value,
                shape=(2,),
                dtype=np.float32
            )

        # --- Espacio de observaciones ---
        sensor_low = np.array([0.0] * self.total_sensors, dtype=np.float32)
        sensor_high = np.array([1000.0] * self.total_sensors, dtype=np.float32)
        pos_low = np.array([0.0], dtype=np.float32)
        pos_high = np.array([(self.total_sensors - 1) * 1000.0], dtype=np.float32)

        # Dimensiones de la imagen de la cámara
        self.cam_height = 96
        self.cam_width = 96
        cam_low = np.zeros((self.cam_height, self.cam_width), dtype=np.uint8)
        cam_high = np.full((self.cam_height, self.cam_width), 255, dtype=np.uint8)

        observation_low = {
            "sensors": np.concatenate((sensor_low, pos_low)),
            "camera": cam_low
        }
        observation_high = {
            "sensors": np.concatenate((sensor_high, pos_high)),
            "camera": cam_high
        }

        self.observation_space = spaces.Dict({
            "sensors": spaces.Box(
                low=observation_low["sensors"],
                high=observation_high["sensors"],
                shape=(self.total_sensors + 1,),
                dtype=np.float32
            ),
            "camera": spaces.Box(
                low=0, high=255,
                shape=(1,self.cam_height, self.cam_width),
                dtype=np.uint8
            ),
            "pid": spaces.Box(
                low=0, high=100,
                shape=(3,),
                dtype=np.uint8
            )
        })

        self.finish_point = self.robot.getFromDef(self.finish_name)
        if not self.finish_point:
            print(f"Advertencia: No se encontró el nodo FINISH_POINT con DEF: {self.finish_name}. La detección de final de vuelta no funcionará.")

        # --- Estado interno (se actualiza en reset y step) ---
        self.sensor_values = np.zeros(self.total_sensors, dtype=np.float32)
        self.pos = (self.total_sensors - 1) * 1000.0 / 2.0
        self.ref = (self.total_sensors - 1) * 1000.0 / 2.0
        self.current_step_count = 0


        # Posición procesada a partir de la cámara
        self.last_processed_pos = 0
        self.camera_pos = 0

        # Estado del PID
        self.y = 0
        self.y_hist1 = 0
        self.y_hist2 = 0
        self.delta_y = 0
        self.delta2_y = 0
        self.normalization_pid = normalization_pid
        self.normalization_error = normalization_error

        self.total_step_count = 0

        self.last_position = self.robot_node.getField("translation").getSFVec3f()  # Para detectar atascamiento
        self.stuck_counter = 0
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_times = []
        self.episode = 0
        self.episode_reward = 0

        self.log = log
        self.alg_name = alg_name
        self.current_position = None
        self.current_track_idx = 0
        self.prev_track_idx = None
        self.distance_traveled = 0

        print("RobotEnv inicializado correctamente.")

    def _get_observation_sensors(self):
        """
        Lee los sensores IR y calcula la posición de la línea (promedio ponderado estilo QTR).

        Retorna:
            np.ndarray: Valores de los sensores, y posición de la línea.
        """
        self.sensor_values = [sensor.getValue() for sensor in self.ir_sensors]
        for i in self.sensor_values:
            if math.isnan(i):
                temp = np.zeros(self.total_sensors, dtype=np.float32)
                self.sensor_values = temp
                break

        # Índices de los sensores centrales y de los extremos
        center_indices = [self.total_sensors // 2 - 1, self.total_sensors // 2]
        edge_indices = [0, 1, self.total_sensors - 2, self.total_sensors - 1]

        # Detectar qué sensores ven la línea
        line_detected = [i for i, v in enumerate(self.sensor_values) if v < self.umbral]
        center_detected = all(self.sensor_values[idx] < self.umbral for idx in center_indices)
        edge_detected = [idx for idx in edge_indices if self.sensor_values[idx] < self.umbral]

        # Si ambos sensores centrales ven la línea, se ignoran los extremos para la posición
        if center_detected:
            valid_indices = [i for i in range(self.total_sensors) if i not in edge_indices]
        else:
            # Usar todos los sensores
            valid_indices = list(range(self.total_sensors))

        # Promedio ponderado estilo QTR usando valid_indices
        weights = [max(0, self.umbral - self.sensor_values[i]) for i in valid_indices]
        total = sum(weights)
        if total > 0:
            avg = sum(i * 1000 * w for i, w in zip(valid_indices, weights))
            self.pos = avg / total
        else:
            # Sin línea detectada: se usa el extremo según la última posición conocida
            if self.pos < (self.total_sensors - 1) * 1000 / 2:
                return np.concatenate((self.sensor_values, [0.0])).astype(np.float32)
            else:
                return np.concatenate((self.sensor_values, [(self.total_sensors - 1) * 1000])).astype(np.float32)

        return np.concatenate((self.sensor_values, [np.float32(self.pos)])).astype(np.float32)


    def _get_original_image(self):
        """
        Obtiene la imagen cruda de la cámara.

        Retorna:
            bytes: Imagen de Webots en formato BGRA (H, W, 4).
        """
        image = self.camera.getImage()
        return image

    def _get_observation_camera(self,image):
        """
        Procesa la imagen de la cámara y la redimensiona a (cam_height, cam_width).
        Según use_binarized_camera, la imagen es binarizada o en escala de grises.

        Parámetros:
            image (bytes): Imagen cruda de la cámara.

        Retorna:
            np.ndarray: Imagen (1, H, W) con dtype=uint8 (canal primero).
        """
        width = self.camera.getWidth()
        height = self.camera.getHeight()
        target_height, target_width = self.cam_height, self.cam_width

        if image is None:
            return np.zeros((1, target_height, target_width), dtype=np.uint8)  # Canal primero

        if self.use_binarized_camera:
            # Imagen binarizada
            processed = self._get_thresholded_image(image)
        else:
            # Imagen en escala de grises sin binarizar
            img_array = np.frombuffer(image, dtype=np.uint8).reshape((height, width, 4))
            rgb_array = img_array[:, :, [2, 1, 0]]
            processed = np.dot(rgb_array[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)

        # Redimensionar al tamaño fijo
        resized = cv2.resize(processed, (target_width, target_height), interpolation=cv2.INTER_AREA)
        return resized[np.newaxis, :, :]  # Canal primero: (1, H, W)

    def _get_thresholded_image(self,image):
        """
        Binariza la imagen para resaltar la línea blanca.
        Mantiene las dimensiones originales de la cámara (sin redimensionar).

        Parámetros:
            image (bytes): Imagen cruda de la cámara.

        Retorna:
            np.ndarray: Imagen binaria (H, W) con dtype=uint8 y valores 0 o 255.
        """

        if image is None:
            width = self.camera.getWidth()
            height = self.camera.getHeight()
            return np.zeros((height, width), dtype=np.uint8)

        # Dimensiones originales
        width = self.camera.getWidth()
        height = self.camera.getHeight()

        # Convertir BGRA a escala de grises
        img_array = np.frombuffer(image, dtype=np.uint8).reshape((height, width, 4))
        rgb_array = img_array[:, :, [2, 1, 0]]
        grey = np.dot(rgb_array[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)

        # Umbralizar: línea blanca = 255, resto = 0
        _, binary = cv2.threshold(grey, 200, 255, cv2.THRESH_BINARY)

        return binary

    def _get_line_position_from_camera(self,processed_image):
        """
        Calcula la desviación horizontal de la línea respecto al centro de la imagen,
        usando el contorno más grande de la franja inferior.

        Parámetros:
            processed_image (np.ndarray): Imagen procesada (1, H, W).

        Retorna:
            int: Desviación en píxeles (negativa a la izquierda del centro).
        """
        #camera_image = self._get_thresholded_image(image)
        camera_image = processed_image[0]  # Imagen ya procesada (H, W), la misma que va en la observación
        camera_image = camera_image[np.newaxis, :, :]  # Asegurar forma (1, H, W)

        # Recortar la franja inferior de la imagen (últimas slice_height filas)
        slice_height = 20
        cropped = camera_image[0,-slice_height:, :]

        # Ancho y centro de la imagen
        width = camera_image.shape[1]
        center_x = width // 2

        # Buscar los contornos (la línea)
        contours, _ = cv2.findContours(cropped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            if self.last_processed_pos < 0:
                return -center_x
            else:
                return center_x

        # Seleccionar el contorno más grande
        largest_contour = max(contours, key=cv2.contourArea)

        # Calcular el centroide del contorno con momentos
        M = cv2.moments(largest_contour)
        if M["m00"] == 0:
            if self.last_processed_pos < 0:
                return -center_x
            else:
                return center_x
        cx = int(M["m10"] / M["m00"])

        # Desviación respecto al centro
        distance = cx - center_x
        self.last_processed_pos = distance
        self.camera_pos = distance
        return distance


    def _get_pid_state(self,pos):
        """
        Actualiza el estado del PID con el error actual.

        Parámetros:
            pos (float): Error actual (desviación de la línea).

        Retorna:
            list: [y, delta_y, delta2_y] (error, primera y segunda diferencia).
        """
        self.y = pos
        self.delta_y = self.y  - self.y_hist1
        self.delta2_y = self.y - 2*self.y_hist1 + self.y_hist2
        state = [self.y,self.delta_y,self.delta2_y]
        self.y_hist2 = self.y_hist1
        self.y_hist1 = self.y
        return state

    def _get_observation(self):
        """
        Construye la observación completa del entorno.

        Retorna:
            dict: Claves "sensors", "camera", "processed_pos" y "pid_state".
        """
        image = self._get_original_image()
        processed_image = self._get_observation_camera(image)
        pos = self._get_line_position_from_camera(processed_image)
        return {
            "sensors": self._get_observation_sensors(),
            "camera": processed_image,
            "processed_pos": pos,
            "pid_state" : self._get_pid_state(pos)
        }
    def _is_out_of_line(self):
        """
        Indica si el robot se salió de la línea.

        Retorna:
            bool: True si ningún sensor IR detecta la línea.
        """
        for value in self.sensor_values:
            if value < self.umbral:
                return False  # Sigue en la línea si algún sensor la detecta
        return True  # Fuera de la línea

    def _is_finished(self):
        """
        Indica si el robot llegó a la meta (distancia en XY menor a 0.1).

        Retorna:
            bool: True si el robot está dentro del radio de la meta.
        """
        if not self.finish_point or not self.robot_node:
            return False
        robot_position = self.robot_node.getField("translation").getSFVec3f()
        finish_position = self.finish_point.getField("translation").getSFVec3f()
        # Distancia solo en XY: el origen del robot está más abajo y la altura no es necesaria
        distance = math.sqrt(
            (robot_position[0] - finish_position[0])**2 +
            (robot_position[1] - finish_position[1])**2
        )
        if distance < 0.1:  # Radio de detección (ajustable)
            return True
        return False

    def reset(self, seed=None, options=None):
        """
        Reinicia el episodio: reposiciona el robot y limpia el estado interno.

        Parámetros:
            seed (int | None): Semilla aleatoria.
            options (dict | None): Opciones adicionales (no se usan).

        Retorna:
            tuple: (observation, info).
        """
        super().reset(seed=seed)  # Necesario para Gymnasium
        self.robot.simulationResetPhysics()
        self.set_robot_to_start()
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        for i in range(10):
            self.left_motor.setVelocity(0.0)
            self.right_motor.setVelocity(0.0)
            self.robot.step(self.timestep)

        self.pos = (self.total_sensors - 1) * 1000.0 / 2.0  # Centro
        self.ref = (self.total_sensors - 1) * 1000.0 / 2.0  # Centro
        self.current_step_count = 0

        # Posición procesada a partir de la cámara
        self.last_processed_pos = 0

        # Estado del PID
        self.y = 0
        self.y_hist1 = 0
        self.y_hist2 = 0
        self.delta_y = 0
        self.delta2_y = 0

        observation = self._get_observation()
        info = {}  # Información adicional (vacía por ahora)

        self.episode_reward = 0
        self.start_time = self.robot.getTime()

        if self.track_points:
            self.current_position = self.robot_node.getField("translation").getSFVec3f()
            self.prev_track_idx = self._next_track_point(self.current_position,0)
        else:
            self.current_position = None
            self.prev_track_idx = None
        self.distance_traveled = 0
        return observation, info

    def step(self, action):
        """
        Aplica una acción, avanza la simulación un paso y calcula la recompensa.

        Parámetros:
            action (np.ndarray): (Kp, Ki, Kd) si is_pid, o (mult. izquierdo, mult. derecho) si no.

        Retorna:
            tuple: (observation, reward, terminated, truncated, info).
        """
        self.current_step_count += 1
        self.total_step_count += 1

        if self.is_pid:
            Kp,Ki,Kd = action
            u = Ki/ self.normalization_pid * self.y - Kp/ self.normalization_pid * self.delta_y - Kd/ self.normalization_pid * self.delta2_y
            #u = max(-1.0, min(1.0, u))  # Limitar u entre -1 y 1
            vel_izq = 0.5 - u
            vel_der = 0.5 + u
            vel_izq = max(0.0, min(1.5, vel_izq))
            vel_der = max(0.0, min(1.5, vel_der))
            self.left_motor.setVelocity(vel_izq*self.base_speed)
            self.right_motor.setVelocity(vel_der*self.base_speed)
            #print(f"Error leido: {self.y} PID Action: Kp={Kp:.2f}, Ki={Ki:.2f}, Kd={Kd:.2f} => Velocities: Left={vel_izq:.2f}, Right={vel_der:.2f}")
        else:
            left_vel_mult = action[0]
            right_vel_mult = action[1]
            if self._check_all_white():
                left_vel_mult = 1
                right_vel_mult = 1
                self.pos = 0
            self.left_motor.setVelocity(left_vel_mult*self.base_speed)
            self.right_motor.setVelocity(right_vel_mult*self.base_speed)

        if self.track_points:
            self.current_position = self.robot_node.getField("translation").getSFVec3f()
            self.current_track_idx = self._next_track_point(self.current_position,self.prev_track_idx)
            track_progress = self.current_track_idx - self.prev_track_idx  # >0 avanza, <0 retrocede
            if self.current_track_idx > self.prev_track_idx:
                self.distance_traveled += 1  # Avanza
            elif self.current_track_idx < self.prev_track_idx:
                self.distance_traveled -= 1  # Retrocede

            self.prev_track_idx = self.current_track_idx

        if self.robot.step(self.timestep) == -1:
            print("Simulación terminada por Webots.")
            try:
                observation = self._get_observation()
            except Exception:
                observation = {
                    "sensors": np.zeros(self.observation_space.spaces["sensors"].shape, dtype=np.float32),
                    "camera": np.zeros(self.observation_space.spaces["camera"].shape, dtype=np.uint8)
                }

            return observation, 0.0, True, True, {}  # observation, reward, terminated, truncated, info

        observation = self._get_observation()

        # --- Calcular la recompensa ---
        is_out = self._is_out_of_line()
        is_finished_lap = self._is_finished()
        info = {'is_out': is_out, 'is_finished_lap': is_finished_lap,'lap_time': 0}  # Información adicional
        reward = 0

        # Verificar si se completó una vuelta válida
        is_valid_lap_completed = is_finished_lap and self.distance_traveled >= self.track_points_tolerance

        if self.is_pid:
            # 1. Recompensa por seguimiento de línea
            next_y = observation["pid_state"][0]  # [y, delta_y, delta2_y]
            line_error = abs(next_y - 0) / 50  # Normalizado 0-1
            line_reward = 1.0 - line_error  # 1.0 cuando es perfecto, 0.0 con el error máximo

            # 2. Recompensa por velocidad (proporcional al seguimiento de línea)
            avg_speed = (vel_izq + vel_der) / 2.0
            speed_reward = avg_speed * line_reward  # Solo se recompensa la velocidad si sigue bien la línea

            # 3. Recompensa por progreso en la pista
            progress_reward = 0.0
            if self.track_points:
                if track_progress > 0:
                    progress_reward = 5.0  # Recompensa significativa por avanzar
                elif track_progress < 0:
                    progress_reward = -5.0  # Penalización por retroceder


            # 4. Penalización fuerte por salirse de la línea
            out_penalty = 0
            if is_out:
                out_penalty = -20.0

            # 5. Recompensa grande por completar la vuelta
            completion_reward = 0.0
            if is_valid_lap_completed:
                completion_reward = 100.0

            # Combinar todas las recompensas
            reward = (
                line_reward +                 # Seguir la línea
                speed_reward +                # Velocidad
                progress_reward +             # Progreso
                out_penalty +                 # Penalización por salirse
                completion_reward             # Bono final
            )
        else:
            # 1. Recompensa por seguimiento de línea
            max_error = (self.total_sensors - 1) * 1000.0 / 2.0
            line_error = abs(self.pos - self.ref) / max_error  # Normalizado 0-1
            line_reward = 1.0 - line_error  # 1.0 cuando es perfecto, 0.0 con el error máximo

            # 2. Recompensa por velocidad (proporcional al seguimiento de línea)
            avg_speed = (left_vel_mult + right_vel_mult) / 2.0
            speed_reward = avg_speed * line_reward  # Solo se recompensa la velocidad si sigue bien la línea

            # 3. Recompensa por progreso en la pista
            progress_reward = 0.0
            if self.track_points:
                if track_progress > 0:
                    progress_reward = 5.0  # Recompensa significativa por avanzar
                elif track_progress < 0:
                    progress_reward = -5.0  # Penalización por retroceder

            # 4. Penalización fuerte por salirse de la línea
            out_penalty = 0
            if is_out:
                out_penalty = -20.0

            # 5. Recompensa grande por completar la vuelta
            completion_reward = 0.0
            if is_valid_lap_completed:
                completion_reward = 100.0

            # Combinar todas las recompensas
            reward = (
                line_reward +                 # Seguir la línea
                speed_reward +                # Velocidad
                progress_reward +             # Progreso
                out_penalty +                 # Penalización por salirse
                completion_reward             # Bono final
            )


        self.episode_reward += reward
        # --- Determinar terminación y truncamiento ---
        terminated = False
        if is_out or is_finished_lap:
            terminated = True
            self.episode +=1
            lap_time = self.robot.getTime() - self.start_time
            if self.log:
                self.episode_rewards.append(self.episode_reward)
                self.episode_lengths.append(self.current_step_count)
                if is_out:
                    self.episode_times.append(0)
                else:
                    if self.track_points and self.current_track_idx  < self.track_points_tolerance:
                        print(f"Vuelta no válida: Solo se recorrió {self.distance_traveled} puntos de la pista (mínimo {self.track_points_tolerance}).")
                        info['is_finished_lap'] = False  # Marcar la vuelta como no válida
                        self.episode_times.append(0)
                    else:
                        self.episode_times.append(lap_time)
                        info['lap_time'] = lap_time
                        print("¡Vuelta completada!")
                        print(f"Episodio: {self.episode+1} ,Episodio terminado: Robot completó la vuelta en el paso {self.current_step_count}. Pasos globales totales: {self.total_step_count}. Tiempo total: {lap_time}")
            else:
                info['lap_time'] = lap_time
            if is_out: print(f"Episodio: {self.episode+1}, Episodio terminado: Robot fuera de línea en el paso {self.current_step_count}. Pasos globales totales: {self.total_step_count}. Distancia recorrida: {self.distance_traveled}")

        truncated = False
        if self.current_step_count >= self.max_episode_steps:
            truncated = True
            print(f"Episodio truncado: Máximo de pasos alcanzado ({self.max_episode_steps}).")

        return observation, reward, terminated, truncated, info

    def set_robot_to_start(self):
        """
        Reposiciona el robot en la posición y rotación iniciales de la pista.
        """
        if not self.robot_node:
            print("Error: robot_node no está definido. No se puede reposicionar.")
            return
        try:
            self.robot_node.getField("translation").getSFVec3f()
        except Exception as e:
            print(f"Error al acceder a robot_node, re-obteniendo: {e}")
            self.robot_node = self.robot.getFromDef(self.node_name)  # Intentar re-obtenerlo
            if not self.robot_node:
                print("Error crítico: No se pudo re-obtener robot_node.")
                return

        initial_position = [-0.425236, -1.0697, -0.026]
        initial_rotation = [0, 0, 1, 1.55]

        translation_field = self.robot_node.getField("translation")
        rotation_field = self.robot_node.getField("rotation")

        if translation_field and rotation_field:
            translation_field.setSFVec3f(initial_position)
            rotation_field.setSFRotation(initial_rotation)
            self.robot_node.resetPhysics()
        else:
            print("Error: No se pudieron obtener los campos 'translation' o 'rotation' del robot_node.")

    def _next_track_point(self,current_position, prev_idx, lookahead=5):
        """
        Encuentra el índice del punto de la pista más cercano dentro de una ventana de `lookahead` puntos,
        permitiendo un mejor seguimiento en trayectorias densas.

        Parámetros:
            current_position (list): Posición actual del robot en formato [x, y, z].
            prev_idx (int): Índice del punto más cercano en la iteración anterior.
            lookahead (int): Número de puntos adelante que se considerarán para detectar el avance.

        Retorna:
            int: Índice del nuevo punto más cercano en track_points.
        """
        x, y = current_position[0], current_position[1]  # Solo se trabaja en XY

        # Rango de búsqueda: el punto anterior y hasta `lookahead` puntos adelante
        min_idx = max(0, prev_idx - 1)
        max_idx = min(len(self.track_points) - 1, prev_idx + lookahead)

        min_dist = float('inf')
        best_idx = prev_idx  # Se parte del punto actual

        for i in range(min_idx, max_idx + 1):  # Recorrer la ventana de búsqueda
            px, py = self.track_points[i]
            dist = math.sqrt((x - px) ** 2 + (y - py) ** 2)

            if dist < min_dist:
                min_dist = dist
                best_idx = i  # Nuevo mejor punto encontrado

        return best_idx

    def render(self):
        """
        No hace nada: Webots maneja su propio renderizado.
        Podría usarse para imprimir información de depuración si es necesario.
        """
        pass
    def _check_all_white(self):
        """
        Indica si todos los sensores IR ven blanco.

        Retorna:
            bool: True si ningún sensor supera el umbral.
        """
        for i in self.sensor_values:
            if (i>self.umbral):
                return False
        return True

    def check_all_white(self):
        """
        Versión pública de _check_all_white.

        Retorna:
            bool: True si ningún sensor supera el umbral.
        """
        for i in self.sensor_values:
            if (i>self.umbral):
                return False
        return True

    def close(self):
        """
        Detiene el robot, libera el controlador y, si log está activo,
        guarda los datos del entrenamiento en Data/<alg_name>data.csv.
        """
        print("Cerrando RobotEnv.")
        self.left_motor.setVelocity(0)
        self.right_motor.setVelocity(0)
        self.robot.step(self.timestep)

        # Limpieza interna del controlador
        try:
            self.robot.cleanup()
        except Exception:
            pass
        if self.log:
            df = pd.DataFrame({
                'Recompensa': self.episode_rewards,
                'Duracion': self.episode_lengths,
                'Tiempo': self.episode_times
            })

            # Guardar el DataFrame en un archivo CSV
            df.to_csv(f'Data/{self.alg_name}data.csv', index=False)

    def getTime(self):
        """
        Retorna:
            float: Tiempo actual de la simulación en segundos.
        """
        return self.robot.getTime()

    def getCurrentPos(self):
        """
        Retorna:
            list: Posición actual del robot [x, y, z].
        """
        return self.robot_node.getField("translation").getSFVec3f()

