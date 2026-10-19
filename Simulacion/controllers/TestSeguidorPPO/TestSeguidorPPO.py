import sys
import os
import torch
import numpy as np

directorio_actual = os.path.dirname(os.path.abspath(__file__))
directorio_padre = os.path.dirname(directorio_actual)
sys.path.append(directorio_padre)

from RobotEnv import RobotEnv
from PPO import PPO, ActorCriticCNN

# --- Configuración ---
model_path = "model.pt"  # Modelo entrenado
device = 'cpu'     #todos los experimentos se hicieron en CPU, si quieres usar GPU cambia a 'cuda'

env = RobotEnv(
    log=False,    
    max_episode_steps=None,
    track_points_name=None, 
    track_points_tolerance=90,
    base_speed=50,   #debe coincidir con la velocidad base usada en el entrenamiento
    is_pid=False, 
    use_binarized_camera=True,  # Cambia a True si tu modelo fue entrenado con cámaras binarizadas
)

camera_space = env.observation_space.spaces["camera"]
policy = ActorCriticCNN(camera_space, env.action_space).to(device)

model = PPO(
    env=env,
    policy=policy,
    device=device,
    use_camera_only=True
)
model.load_model(model_path)

# --- Test Loop ---
observation, info = env.reset()
done = False
total_reward = 0
step = 0

while not done:
    obs_camera = observation["camera"]
    obs_tensor = torch.Tensor(obs_camera).to(device)
    with torch.no_grad():
        action, _, _, _ = policy.get_action_and_value(obs_tensor)
    action_np = action.cpu().numpy()
    if action_np.ndim > 1:
        action_np = action_np.squeeze(0)
    observation, reward, terminated, truncated, info = env.step(action_np)
    done = terminated or truncated
    total_reward += reward
    step += 1    

print(f"Tiempo de vuelta {info['lap_time']:.2f} segundos")
env.close()