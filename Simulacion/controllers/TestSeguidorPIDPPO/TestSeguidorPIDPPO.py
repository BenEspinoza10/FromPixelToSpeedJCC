import sys
import os
import torch
import numpy as np

directorio_actual = os.path.dirname(os.path.abspath(__file__))
directorio_padre = os.path.dirname(directorio_actual)
sys.path.append(directorio_padre)

from RobotEnvContinueParallel import RobotEnvContinue
from PIDPPO import PIDPPO, ActorCriticCNN

# --- Configuración ---
model_path = "ActualModels/Model_PIDPPO_8CM_RUN_5.pt"  # Cambia esto si tu modelo tiene otro nombre
device = 'cpu'

env = RobotEnvContinue(
    log=False,
    alg_name='PPO_TEST',
    max_episode_steps=100000,
    track_points_name=None,  # Puedes probar sin pista
    track_points_tolerance=90,
    base_speed=50, 
    is_pid=True,
    normalization_pid=10,
    normalization_error=1
)

obs_space = env.observation_space.spaces["pid"]
policy = ActorCriticCNN(obs_space, env.action_space).to(device)

model = PIDPPO(
    env=env,
    policy=policy,
    device=device,    
)
model.load_model(model_path)

# --- Test Loop ---
observation, info = env.reset()
done = False
total_reward = 0
step = 0

while not done:
    obs_pid = observation["pid_state"]
    obs_tensor = torch.Tensor(obs_pid).to(device)
    with torch.no_grad():
        action, _, _, _ = policy.get_action_and_value(obs_tensor)        
    action_np = action.cpu().numpy()       
    observation, reward, terminated, truncated, info = env.step(action_np)
    done = terminated or truncated
    total_reward += reward
    step += 1

    #if step % 2 == 0:
        # Construye el nombre del archivo con el número de paso
        #filename = os.path.join(images_dir, f"imagen_step{step}.png")
        # Llama a la función del entorno para guardar la imagen
        #env.save_picture(filename)

print(f"Tiempo de vuelta {info['lap_time']:.2f} segundos")
env.close()