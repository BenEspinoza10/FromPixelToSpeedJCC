import multiprocessing as mp
import subprocess
import time
import os
import sys
import threading
import queue
import traceback
from typing import List, Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces

# Agregar el directorio padre al path para importar módulos
directorio_actual = os.path.dirname(os.path.abspath(__file__))
directorio_padre = os.path.dirname(directorio_actual)
sys.path.append(directorio_padre)


from RobotEnv import RobotEnv
from PPO import PPO, ActorCriticCNN
import time

def environment_worker_function(env_id: int, experience_queue: mp.Queue,
                                control_queue: mp.Queue, n_steps: int,
                                env_config: dict, shared_dict: dict,port:int,experiment: str):
        """
        Worker que maneja un entorno específico y recolecta experiencias.

        Parámetros:
            env_id (int): Índice del entorno (también define el DEF Velocista<env_id>).
            experience_queue (mp.Queue): Cola para enviar experiencias al entrenador.
            control_queue (mp.Queue): Cola para recibir actualizaciones de política o la señal de parada.
            n_steps (int): Pasos por rollout.
            env_config (dict): Configuración de la pista (pista, tolerancia, base_speed, max_episode_steps).
            shared_dict (dict): Diccionario compartido con la bandera 'training_active'.
            port (int): Puerto de la instancia de Webots.
            experiment (str): Nombre del experimento, usado al guardar los datos.
        """
        try:
            print(f"Iniciando worker del entorno {env_id}")

            # Extraer nombre de la pista del archivo xlsx
            track_name = os.path.basename(env_config['pista']).replace('TrackPoints.xlsx', '')

            # Crear entorno
            env = RobotEnv(
                node_name=f'Velocista{env_id}',
                log=True,
                alg_name=f'{experiment}_{track_name}',
                max_episode_steps=env_config['max_episode_steps'],
                track_points_name=env_config['pista'],
                track_points_tolerance=env_config['tolerancia'],
                base_speed=env_config['base_speed'],port=port,use_binarized_camera=True
            )

            # Esperar a recibir la política inicial
            print(f"Env {env_id}: Esperando política inicial...")
            while True:
                try:
                    msg = control_queue.get(timeout=1)
                    if msg['type'] == 'policy_update':
                        policy_state = msg['policy_state']
                        break
                except queue.Empty:
                    continue

            # Crear política local
            device = 'cpu'
            camera_space = env.observation_space.spaces["camera"]
            policy = ActorCriticCNN(camera_space, env.action_space).to(device)
            policy.load_state_dict(policy_state)
            policy.eval()

            print(f"Env {env_id}: Política inicializada")

            # Reinicio inicial del entorno
            next_obs_raw, _ = env.reset()
            next_obs = next_obs_raw["camera"] if isinstance(next_obs_raw, dict) else next_obs_raw
            next_done = False

            while shared_dict['training_active']:
                # Recolectar experiencias para n_steps
                experiences = {
                    'observations': [],
                    'actions': [],
                    'rewards': [],
                    'dones': [],
                    'values': [],
                    'logprobs': [],
                    'finished':[],
                }

                for step in range(n_steps):
                    if not shared_dict['training_active']:
                        break

                    obs_tensor = torch.tensor(next_obs).float().to(device)

                    with torch.no_grad():
                        action, logprob, _, value = policy.get_action_and_value(obs_tensor.unsqueeze(0))

                    # Guardar experiencia
                    experiences['observations'].append(next_obs.copy())
                    experiences['actions'].append(action.cpu().numpy().squeeze())
                    experiences['values'].append(value.item())
                    experiences['logprobs'].append(logprob.item())
                    experiences['dones'].append(next_done)

                    # Ejecutar acción en el entorno
                    action_np = action.cpu().numpy().squeeze()
                    next_obs_raw, reward, terminated, truncated, info = env.step(action_np)
                    next_obs = next_obs_raw["camera"] if isinstance(next_obs_raw, dict) else next_obs_raw
                    next_done = terminated or truncated
                    # Se adjunta env_id para saber qué entorno completó la vuelta
                    experiences['finished'].append((env_id, info['is_finished_lap'], info['lap_time']))

                    experiences['rewards'].append(reward)

                    # Reiniciar si terminó el episodio
                    if next_done:
                        next_obs_raw, _ = env.reset()
                        next_obs = next_obs_raw["camera"] if isinstance(next_obs_raw, dict) else next_obs_raw
                        next_done = False

                if not shared_dict['training_active']:
                    break

                # Calcular valor del siguiente estado
                obs_tensor = torch.tensor(next_obs).float().to(device)
                with torch.no_grad():
                    next_value = policy.get_value(obs_tensor.unsqueeze(0)).item()

                experiences['next_value'] = next_value
                experiences['next_done'] = next_done
                experiences['env_id'] = env_id

                # Enviar experiencias al entrenador principal
                try:
                    experience_queue.put(experiences, timeout=5)
                except queue.Full:
                    print(f"Env {env_id}: Queue llena, descartando experiencias")

                # Esperar actualización de política
                try:
                    msg = control_queue.get(timeout=30)  # Tiempo de espera más largo
                    if msg['type'] == 'policy_update':
                        policy.load_state_dict(msg['policy_state'])
                        policy.eval()
                    elif msg['type'] == 'stop':
                        break
                except queue.Empty:
                    print(f"Env {env_id}: Timeout esperando actualización de política")
                    continue

            env.close()
            print(f"Env {env_id}: Worker terminado")

        except Exception as e:
            print(f"Error en worker del entorno {env_id}: {e}")
            import traceback
            traceback.print_exc()

class SharedPPOTrainer:
    """
    Entrenador PPO que comparte experiencias entre múltiples simuladores Webots.
    Cada simulador recolecta experiencias que se combinan para entrenar un único modelo.
    """

    def __init__(self, world_files: List[str], base_port: int = 1234, base_speed: float = 20):
        """
        Parámetros:
            world_files (List[str]): Rutas de los mundos .wbt (uno por entorno).
            base_port (int): Puerto del primer Webots; el entorno i usa base_port + i.
            base_speed (float): Velocidad base de los motores, común a todos los entornos.
        """
        self.world_files = world_files
        self.num_environments = len(world_files)
        self.base_port = base_port
        self.base_speed = base_speed

        # Obtener la ruta base del proyecto dinámicamente
        script_dir = os.path.dirname(os.path.abspath(__file__))
        controllers_dir = os.path.dirname(script_dir)
        track_points_dir = os.path.join(controllers_dir, "TrackPoints")

        # Configuraciones para cada mundo con rutas dinámicas
        self.env_configs = [
            {
                'pista': os.path.join(track_points_dir, 'NormalTrackPoints.xlsx'),
                'tolerancia': 48,
                'base_speed': self.base_speed,
                'max_episode_steps': 5000
            },
            {
                'pista': os.path.join(track_points_dir, 'ComplexTrackPoints.xlsx'),
                'tolerancia': 85,
                'base_speed': self.base_speed,
                'max_episode_steps': 5000
            },
            {
                'pista': os.path.join(track_points_dir, 'SimpleTrackPoints.xlsx'),
                'tolerancia': 18,
                'base_speed': self.base_speed,
                'max_episode_steps': 5000
            }
        ]

        # Extender configuraciones si hay más mundos
        while len(self.env_configs) < self.num_environments:
            self.env_configs.extend(self.env_configs)

        self.webots_processes = []

        # Colas para la comunicación entre procesos
        self.experience_queues = []
        self.control_queues = []

        # Variables compartidas para sincronización
        self.manager = mp.Manager()
        self.shared_dict = self.manager.dict()
        self.shared_dict['training_active'] = True
        self.shared_dict['update_count'] = 0

    def start_webots_instances(self):
        """
        Inicia una instancia de Webots por mundo, cada una en su propio puerto.
        """
        print(f"Iniciando {self.num_environments} instancias de Webots...")
        webots_path = os.getenv('WEBOTS_HOME')
        if not webots_path:
            raise Exception("La variable de entorno WEBOTS_HOME no está configurada.")
        for i, world_file in enumerate(self.world_files):
            if not os.path.exists(world_file):
                raise FileNotFoundError(f"Archivo de mundo no encontrado: {world_file}")

            full_executable_path = os.path.join(webots_path, "msys64", "mingw64", "bin", "webots.exe")
            quoted_executable_path = f'"{full_executable_path}"'

            command_str = f'{quoted_executable_path} --batch --mode=fast --port={self.base_port + i} --no-rendering'

            command_str += f' "{world_file}"'

            print(f"PID {os.getpid()}: Lanzando Webots con el comando: {command_str}")

            proc = subprocess.Popen(
                command_str,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False
            )
            self.webots_processes.append(proc)

        print("Esperando a que Webots esté listo...")

    def stop_webots_instances(self):
        """
        Detiene todas las instancias de Webots (las fuerza si no terminan a tiempo).
        """
        print("Deteniendo instancias de Webots...")
        for i, proc in enumerate(self.webots_processes):
            try:
                proc.terminate()
                proc.wait(timeout=1)
                print(f"Webots {i} detenido correctamente")
            except subprocess.TimeoutExpired:
                proc.kill()
                print(f"Webots {i} forzado a terminar")
            except Exception as e:
                print(f"Error deteniendo Webots {i}: {e}")


    def train_shared_ppo(self, total_timesteps: int = 1000000,
                        n_steps: int = 256, experimento: str = "SharedPPO", ppo_params=None, device='cpu'):
        """
        Ejecuta el entrenamiento PPO compartido entre múltiples entornos.

        Parámetros:
            total_timesteps (int): Número máximo de pasos de entrenamiento.
            n_steps (int): Pasos por rollout por entorno.
            experimento (str): Nombre del experimento.
            ppo_params (dict | None): Hiperparámetros de PPO; los que falten usan su valor por defecto.
            device (str): Dispositivo de PyTorch para el modelo principal ('cpu' o 'cuda').
        """

        print(f"Iniciando entrenamiento PPO compartido con {self.num_environments} entornos")
        print(f"Total timesteps: {total_timesteps}, Steps per rollout: {n_steps}")

        env_processes = []
        error_log_path = f"{experimento}_train_error.log"
        try:

            # Crear modelo PPO principal
            #device = 'cpu'
            self.device = device
            camera_space = spaces.Box(
                low=0, high=255,
                shape=(1,96, 96),
                dtype=np.uint8
            )
            action_space = spaces.Box(
                low=0,
                high=1,
                shape=(2,),
                dtype=np.float32
            )
            ppo_params = ppo_params or {}
            policy = ActorCriticCNN(camera_space, action_space).to(self.device)

            model = PPO(
                policy=policy,
                n_steps=n_steps,
                n_minibatches=ppo_params.get('n_minibatches', 4),
                update_epochs=ppo_params.get('update_epochs', 10),
                gamma=ppo_params.get('gamma', 0.9),
                learning_rate=ppo_params.get('learning_rate', 1e-4),
                ent_coef=ppo_params.get('ent_coef', 0.02),
                clip_coef=ppo_params.get('clip_coef', 0.2),
                gae_lambda=ppo_params.get('gae_lambda', 0.95),
                vf_coef=ppo_params.get('vf_coef', 0.5),
                max_grad_norm=ppo_params.get('max_grad_norm', 0.5),
                device=self.device,
                model_name=f"{experimento}.pt",
                use_camera_only=True,
                state_space=camera_space,
                action_space=action_space,
                num_envs=self.num_environments,
                use_simulated_annealing=ppo_params.get('use_simulated_annealing', False),
                lr_min=ppo_params.get('lr_min'),
                lr_max=ppo_params.get('lr_max',1e-2),
                sa_initial_temperature=ppo_params.get('sa_initial_temperature', 1.0),
                sa_cooling_rate=ppo_params.get('sa_cooling_rate', 0.95),
                sa_perturbation_scale=ppo_params.get('sa_perturbation_scale', 0.10)
            )

            # Iniciar Webots
            self.start_webots_instances()
            # Crear colas para la comunicación
            for i in range(self.num_environments):
                exp_queue = mp.Queue(maxsize=5)
                ctrl_queue = mp.Queue(maxsize=5)
                self.experience_queues.append(exp_queue)
                self.control_queues.append(ctrl_queue)

            # Iniciar workers de entornos
            env_processes = []
            for i in range(self.num_environments):
                port = self.base_port + i
                p = mp.Process(
                    target=environment_worker_function,  # Función de nivel de módulo (requerido por 'spawn')
                    args=(i, self.experience_queues[i], self.control_queues[i],
                        n_steps, self.env_configs[i], self.shared_dict,port,experimento)
                )
                p.start()
                env_processes.append(p)
                print(f"Worker del entorno {i} iniciado")
                time.sleep(1)  # Dar tiempo a que los workers se inicialicen

            # Enviar política inicial a todos los workers
            initial_policy_state = policy.state_dict()
            for i in range(self.num_environments):
                self.control_queues[i].put({
                    'type': 'policy_update',
                    'policy_state': initial_policy_state
                })

            # Bucle principal de entrenamiento
            global_step = 0
            num_updates = total_timesteps // (n_steps * self.num_environments)
            start_time = time.time()
            self.best_lap_times = [float('inf')] * self.num_environments
            self.best_model_paths = {
                env_id: f"BestModel_{experimento}_env{env_id}.pt"
                for env_id in range(self.num_environments)
            }
            self.has_valid_lap = [False] * self.num_environments
            self.all_envs_valid_lap = False
            self.steps_since_last_improvement = 0

            print(f"Comenzando entrenamiento. Updates totales: {num_updates}")

            for update in range(1, num_updates + 1):
                # Recolectar experiencias de todos los entornos
                all_experiences = []

                print(f"Update {update}/{num_updates}: Recolectando experiencias...")

                for env_id in range(self.num_environments):
                    try:
                        experiences = self.experience_queues[env_id].get(timeout=60)
                        all_experiences.append(experiences)
                    except queue.Empty:
                        print(f"Timeout esperando experiencias del entorno {env_id}")
                        continue

                if len(all_experiences) == 0:
                    print("No se recibieron experiencias, saltando actualización")
                    continue

                # Combinar experiencias de todos los entornos
                combined_experiences = self._combine_experiences(all_experiences)
                global_step += len(combined_experiences['rewards'])  # Pasos reales recibidos de todos los entornos
                if not hasattr(self, 'last_rewards'):
                    self.last_rewards = []
                self.last_rewards.extend(combined_experiences['rewards'])
                if len(self.last_rewards) > 1100:  # Mantener solo las últimas 1100 recompensas
                    self.last_rewards = self.last_rewards[-1100:]

                if not hasattr(self, 'lap_metrics'):
                    self.lap_metrics = []

                # Añadir todos los 'finished' del rollout actual, sin env_id, a las métricas de vuelta
                # Cada entrada de combined_experiences['finished'] es (env_id, is_finished, lap_time)
                self.lap_metrics.extend([(is_finished, lap_time) for env_id, is_finished, lap_time in combined_experiences['finished']])

                # Guardar el mejor modelo por entorno cuando cada mundo mejora su tiempo de vuelta
                improved_in_update = False
                for env_id, is_finished, lap_time in combined_experiences['finished']:
                    if is_finished and lap_time > 0:
                        if lap_time < self.best_lap_times[env_id]:
                            self.best_lap_times[env_id] = lap_time
                            self.has_valid_lap[env_id] = True
                            improved_in_update = True
                            model.save_model(self.best_model_paths[env_id])
                            print(f"Nuevo mejor modelo guardado para env {env_id} en {self.best_model_paths[env_id]} con tiempo de vuelta {lap_time:.3f}s")
                        else:
                            self.has_valid_lap[env_id] = True

                # Mantener solo las últimas 11000 entradas
                if len(self.lap_metrics) > 11000:
                    self.lap_metrics = self.lap_metrics[-11000:]

                # Entrenar el modelo con las experiencias combinadas
                self._train_on_combined_experiences(model, combined_experiences)

                # Enviar política actualizada a todos los workers
                updated_policy_state = policy.state_dict()
                for i in range(self.num_environments):
                    try:
                        self.control_queues[i].put({
                            'type': 'policy_update',
                            'policy_state': updated_policy_state
                        }, timeout=5)
                    except queue.Full:
                        print(f"Queue de control llena para entorno {i}")

                self.shared_dict['update_count'] = update

                if update % 10 == 0:
                    elapsed_time = time.time() - start_time
                    fps = global_step / elapsed_time
                    print(f"Update {update}/{num_updates}, Global Step: {global_step}, "
                          f"FPS: {fps:.1f}, Entornos activos: {len(all_experiences)}")

                # Guardar modelo periódicamente
                #if update % 50 == 0:
                #    model.save_model(f"PPO_model_{experimento}_shared_checkpoint_{update}.pt")


            # Finalizar entrenamiento
            print("Entrenamiento completado. Deteniendo workers...")
            self.shared_dict['training_active'] = False

            # Enviar señal de parada a todos los workers
            for i in range(self.num_environments):
                try:
                    self.control_queues[i].put({'type': 'stop'}, timeout=2)
                except queue.Full:
                    pass

            # Esperar a que terminen todos los workers
            for i, p in enumerate(env_processes):
                p.join(timeout=10)
                if p.is_alive():
                    p.terminate()
                    p.join()
                print(f"Worker del entorno {i} terminado")

            final_model_path = f"Model_{experimento}_final.pt"
            model.save_model(final_model_path)
            print(f"Modelo final guardado en: {final_model_path}")

        except Exception as e:
            print(f"Error en train_shared_ppo ({experimento}): {e}")
            traceback.print_exc()
            try:
                with open(error_log_path, "a", encoding="utf-8") as log_file:
                    log_file.write("\n=== Error entrenamiento {} ===\n".format(experimento))
                    log_file.write(f"Fecha: {time.asctime()}\n")
                    log_file.write(traceback.format_exc())
            except Exception as log_err:
                print(f"No se pudo escribir el log de error: {log_err}")

            self.shared_dict['training_active'] = False
            for i, p in enumerate(env_processes):
                if p.is_alive():
                    try:
                        p.terminate()
                        p.join(timeout=5)
                        print(f"Worker {i} terminado tras error")
                    except Exception as term_err:
                        print(f"No se pudo terminar worker {i}: {term_err}")
        finally:
            self.stop_webots_instances()

    def _combine_experiences(self, experiences_list: List[Dict]) -> Dict:
        """
        Combina las experiencias de múltiples entornos en un único batch.

        Parámetros:
            experiences_list (List[Dict]): Experiencias recibidas de cada worker.

        Retorna:
            Dict: Experiencias combinadas como arrays de NumPy ('finished' queda como lista).
        """
        combined = {
            'observations': [],
            'actions': [],
            'rewards': [],
            'dones': [],
            'values': [],
            'logprobs': [],
            'finished': []
        }

        for exp in experiences_list:
            combined['observations'].extend(exp['observations'])
            combined['actions'].extend(exp['actions'])
            combined['rewards'].extend(exp['rewards'])
            combined['dones'].extend(exp['dones'])
            combined['values'].extend(exp['values'])
            combined['logprobs'].extend(exp['logprobs'])
            combined['finished'].extend(exp['finished'])

        # Convertir a arrays de NumPy
        combined['observations'] = np.array(combined['observations'])
        combined['actions'] = np.array(combined['actions'])
        combined['rewards'] = np.array(combined['rewards'])
        combined['dones'] = np.array(combined['dones'])
        combined['values'] = np.array(combined['values'])
        combined['logprobs'] = np.array(combined['logprobs'])
        # 'finished' se mantiene como lista de tuplas (env_id, is_finished, lap_time)
        # para poder filtrar por entorno al guardar el mejor modelo
        combined['finished'] = combined['finished']

        return combined

    def _train_on_combined_experiences(self, model: PPO, experiences: Dict):
        """
        Carga las experiencias combinadas en los buffers del modelo y ejecuta una actualización PPO.

        Parámetros:
            model (PPO): Modelo a entrenar.
            experiences (Dict): Experiencias combinadas (ver _combine_experiences).
        """
        # Se reutilizan las estructuras internas de PPO
        n_steps = len(experiences['observations'])

        # Llenar los buffers del modelo PPO con las experiencias combinadas
        device = model.device

        # Redimensionar buffers si es necesario
        if model.obs.shape[0] != n_steps:
            obs_shape = experiences['observations'].shape[1:]
            model.obs = torch.zeros((n_steps, 1) + obs_shape).to(device)
            model.actions = torch.zeros((n_steps, 1) + model.action_space.shape).to(device)
            model.logprobs = torch.zeros((n_steps, 1)).to(device)
            model.rewards = torch.zeros((n_steps, 1)).to(device)
            model.dones = torch.zeros((n_steps, 1)).to(device)
            model.values = torch.zeros((n_steps, 1)).to(device)

        # Llenar buffers
        model.obs[:, 0] = torch.tensor(experiences['observations']).to(device)
        model.actions[:, 0] = torch.tensor(experiences['actions']).to(device)
        model.logprobs[:, 0] = torch.tensor(experiences['logprobs']).to(device)
        model.rewards[:, 0] = torch.tensor(experiences['rewards']).to(device)
        model.dones[:, 0] = torch.tensor(experiences['dones']).to(device)
        model.values[:, 0] = torch.tensor(experiences['values']).to(device)

        # Usar el último estado para calcular ventajas (aproximación)
        next_obs = experiences['observations'][-1]
        next_done = torch.tensor(
            [experiences['dones'][-1]],
            dtype=torch.float32,     # Forzar float
            device=device            # Asignar el dispositivo aquí
        )

        # Llamar al método de entrenamiento interno
        model._train(next_obs, next_done)


if __name__ == "__main__":
    # Configurar multiprocessing
    mp.set_start_method('spawn', force=True)

    # Variante de los mundos a usar (sufijo _<cm_value>cm del archivo .wbt)
    cm_value = 7
    port = 1237
    base_speed = 20
    n_steps = 256
    timesteps = 1500000

    # Obtener la ruta base del proyecto dinámicamente
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))  # FromPixelToSpeed
    worlds_dir = os.path.join(project_root, "worlds")

    # Crear lista de mundos dinámicamente usando rutas relativas
    mundos = [
        os.path.join(worlds_dir, f"NormalTrack_{cm_value}cm.wbt"),
        os.path.join(worlds_dir, f"ComplexTrack_{cm_value}cm.wbt"),
        os.path.join(worlds_dir, f"SimpleTrack_{cm_value}cm.wbt")
    ]

    # Crear entrenador compartido
    trainer = SharedPPOTrainer(world_files=mundos, base_port=port, base_speed=base_speed)
    trainer2 = SharedPPOTrainer(world_files=mundos, base_port=port, base_speed=base_speed)
    trainer3 = SharedPPOTrainer(world_files=mundos, base_port=port, base_speed=base_speed)
    trainer4 = SharedPPOTrainer(world_files=mundos, base_port=port, base_speed=base_speed)
    trainer5 = SharedPPOTrainer(world_files=mundos, base_port=port, base_speed=base_speed)
    # Ejecutar entrenamiento compartido
    trainer.train_shared_ppo(
        total_timesteps=timesteps,
        n_steps=n_steps,
        experimento=f"PPO_{cm_value}CM_RUN_1_{base_speed}_speed",
    )

    trainer.stop_webots_instances()

    trainer2.train_shared_ppo(
        total_timesteps=timesteps,
        n_steps=n_steps,
        experimento=f"PPO_{cm_value}CM_RUN_2_{base_speed}_speed",
    )

    trainer2.stop_webots_instances()

    trainer3.train_shared_ppo(
        total_timesteps=timesteps,
        n_steps=n_steps,
        experimento=f"PPO_{cm_value}CM_RUN_3_{base_speed}_speed",
    )

    trainer3.stop_webots_instances()

    trainer4.train_shared_ppo(
        total_timesteps=timesteps,
        n_steps=n_steps,
        experimento=f"PPO_{cm_value}CM_RUN_4_{base_speed}_speed",
    )

    trainer4.stop_webots_instances()

    trainer5.train_shared_ppo(
        total_timesteps=timesteps,
        n_steps=n_steps,
        experimento=f"PPO_{cm_value}CM_RUN_5_{base_speed}_speed",
    )

    trainer5.stop_webots_instances()

