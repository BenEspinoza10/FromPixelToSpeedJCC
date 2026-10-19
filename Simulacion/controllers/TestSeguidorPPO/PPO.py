import time
import numpy as np
import torch.optim as optim

import torch
import torch.nn as nn
from torch.distributions import Normal

class ActorCriticCNN(nn.Module):
    """
    Política Actor-Crítico con una base CNN compartida.
    Acepta las dimensiones de observación y acción para ser más genérica.
    """
    def __init__(self, observation_space, action_space):
        super().__init__()
        cam_shape = observation_space.shape
        input_channels = 1 if len(cam_shape) == 2 else cam_shape[0]
        features_dim = 512  # Default for NatureCNN

        # Use NatureCNN as feature extractor
        self.features_extractor = NatureCNN(input_channels=input_channels, features_dim=features_dim)

        num_actions = action_space.shape[0] if hasattr(action_space, "shape") else action_space.n

        self.actor_mean = nn.Linear(features_dim, num_actions)
        '''
        Esta es mi versión propia
        self.actor_mean = nn.Sequential(
            nn.Linear(features_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions)
        )'''
        self.actor_logstd = nn.Parameter(torch.ones(num_actions) * -0.5)  # Tune this value as needed
        '''
        Esta es mi versión propia
        self.critic = nn.Sequential(
            nn.Linear(features_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )'''

        self.critic = nn.Linear(features_dim, 1) #Esta es la versión de Stable Baselines

    def preprocess(self, x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 3:
            x = x.unsqueeze(1)
        return x.float()

    def get_value(self, x):
        x = self.preprocess(x)
        features = self.features_extractor(x / 255.0)
        return self.critic(features)

    def get_action_and_value(self, x, action=None):
        x = self.preprocess(x)
        features = self.features_extractor(x / 255.0)
        mean = self.actor_mean(features)
        mean = torch.sigmoid(mean)
        std = self.actor_logstd.exp().expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        action = torch.clamp(action, 0.0, 1.0)
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.critic(features)
        return action, logprob, entropy, value


class NatureCNN(nn.Module):
    def __init__(self, input_channels=1, features_dim=512):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )
        # Calculate the output size after conv layers
        with torch.no_grad():
            sample = torch.zeros(1, input_channels, 96, 96)
            n_flatten = self.cnn(sample).shape[1]
        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.cnn(x)
        return self.linear(x)
    
class PPO:
    def __init__(self,
                 env,
                 policy,
                 learning_rate=1e-4,
                 n_steps=128,
                 n_minibatches=4,
                 update_epochs=10,
                 gamma=0.99,
                 gae_lambda=0.95,
                 clip_coef=0.2,
                 ent_coef=0.0,
                 vf_coef=0.5,
                 max_grad_norm=0.5,
                 device='cpu',
                 use_camera_only=False,
                 model_name='PPO'):  # <-- Add this flag

        self.env = env
        self.policy = policy.to(device)
        self.device = device
        self.use_camera_only = use_camera_only

        # Hiperparámetros
        self.lr = learning_rate
        self.n_steps = n_steps
        self.num_envs = 1  # Single env
        self.batch_size = self.n_steps * self.num_envs
        self.n_minibatches = n_minibatches
        self.minibatch_size = self.batch_size // self.n_minibatches
        self.update_epochs = update_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.model_name = model_name

        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr, eps=1e-5)

        # Observation shape for camera only
        obs_shape = env.observation_space.spaces["camera"].shape if use_camera_only else env.observation_space.shape

        self.obs = torch.zeros((self.n_steps, self.num_envs) + obs_shape).to(device)
        self.actions = torch.zeros((self.n_steps, self.num_envs) + env.action_space.shape).to(device)
        self.logprobs = torch.zeros((self.n_steps, self.num_envs)).to(device)
        self.rewards = torch.zeros((self.n_steps, self.num_envs)).to(device)
        self.dones = torch.zeros((self.n_steps, self.num_envs)).to(device)
        self.values = torch.zeros((self.n_steps, self.num_envs)).to(device)

    def _extract_obs(self, obs):
        # Extract camera observation if needed
        if self.use_camera_only:
            if isinstance(obs, dict):
                return obs["camera"]
            return obs
        return obs

    def _collect_rollouts(self, next_obs, next_done):
        for step in range(self.n_steps):
            obs_for_policy = torch.Tensor(self._extract_obs(next_obs)).to(self.device)
            self.obs[step] = obs_for_policy
            self.dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = self.policy.get_action_and_value(obs_for_policy.unsqueeze(0))
                self.values[step] = value.flatten()

            # Squeeze batch dimension if present
            action_np = action.cpu().numpy()
            if action_np.ndim > 1:
                action_np = action_np.squeeze(0)

            self.actions[step] = torch.from_numpy(action_np)
            self.logprobs[step] = logprob

            next_obs_raw, reward, terminated, truncated, info = self.env.step(action_np)
            done = np.logical_or(terminated, truncated)

            self.rewards[step] = torch.tensor(reward).to(self.device)

            # --- Reset env if done ---
            if done:
                if info["is_finished_lap"]:
                    self._save_model(self.model_name)
                next_obs_raw, _ = self.env.reset()

            next_obs = self._extract_obs(next_obs_raw)
            next_done = torch.Tensor([done]).to(self.device)

        return next_obs, next_done

    def _train(self, next_obs, next_done):
        """ Entrena la red neuronal usando los datos recolectados. """
        # Cálculo de Ventajas (GAE) y Retornos
        with torch.no_grad():
            next_obs_tensor = torch.Tensor(next_obs).to(self.device)
            next_value = self.policy.get_value(next_obs_tensor).reshape(1, -1)
            advantages = torch.zeros_like(self.rewards).to(self.device)
            last_gae_lam = 0
            for t in reversed(range(self.n_steps)):
                if t == self.n_steps - 1:
                    next_non_terminal = 1.0 - next_done
                    next_values = next_value
                else:
                    next_non_terminal = 1.0 - self.dones[t + 1]
                    next_values = self.values[t + 1]
                delta = self.rewards[t] + self.gamma * next_values * next_non_terminal - self.values[t]
                advantages[t] = last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            returns = advantages + self.values

        # Aplanar el batch
        b_obs = self.obs.reshape((-1,) + self.env.observation_space.spaces["camera"].shape)
        b_logprobs = self.logprobs.reshape(-1)
        b_actions = self.actions.reshape((-1,) + self.env.action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        # --- Normalize advantages for the whole batch ---
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        # Optimización
        b_inds = np.arange(self.batch_size)
        for epoch in range(self.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, self.batch_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = self.policy.get_action_and_value(
                    b_obs[mb_inds], b_actions[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                mb_advantages = b_advantages[mb_inds]
                # REMOVE normalization here, it's already done above

                # Pérdida de la Política
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - self.clip_coef, 1 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Pérdida del Valor
                v_loss = 0.5 * ((newvalue.view(-1) - b_returns[mb_inds]) ** 2).mean()

                # Pérdida de Entropía
                entropy_loss = entropy.mean()
                
                # Pérdida Total
                loss = pg_loss - self.ent_coef * entropy_loss + self.vf_coef * v_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
    
    def _save_model(self, path="ppo_model.pt"):
        """Guarda el modelo actual en el archivo especificado."""
        torch.save(self.policy.state_dict(), path)
        print(f"Modelo guardado en {path}")

    def save_model(self,path='ppo_model.pt'):
        self._save_model(path=path)
        print(f"Modelo guardado en {path}")

    def load_model(self, path='ppo_model.pt'):
        """Carga los pesos del modelo desde el archivo especificado."""
        self.policy.load_state_dict(torch.load(path, map_location=self.device))
        print(f"Modelo cargado desde {path}")

    def learn(self, total_timesteps, save_every=None, save_path="ppo_model.pt"):
        """
        Función principal para entrenar el agente.

        :param total_timesteps: El número total de pasos de muestreo del entorno.
        :param save_every: Guarda el modelo cada 'save_every' actualizaciones.
        :param save_path: Ruta del archivo para guardar el modelo.
        """
        global_step = 0
        num_updates = int(total_timesteps // self.batch_size)

        next_obs_raw, _ = self.env.reset()
        next_obs = torch.Tensor(self._extract_obs(next_obs_raw)).to(self.device)
        next_done = torch.zeros(self.num_envs).to(self.device)

        start_time = time.time()

        for update in range(1, num_updates + 1):
            next_obs, next_done = self._collect_rollouts(next_obs, next_done)
            self._train(next_obs, next_done)
            global_step = update * self.batch_size
            #print(f"Global Step: {global_step}")
            #print(f"Updates: {update}/{num_updates}, Timesteps per Second: {int(global_step / (time.time() - start_time))}")
            #print("-" * 20)

            if save_every is not None and update % save_every == 0:
                self._save_model(save_path)

        self.env.close()

class AsymmetricActorCriticCNN(nn.Module):
    def __init__(self, camera_space, sensor_space, action_space):
        super().__init__()
        cam_shape = camera_space.shape
        input_channels = cam_shape[0]
        features_dim = 512
        bottleneck_dim = 128
        sensor_dim = sensor_space.shape[0]

        # CNN for camera
        self.features_extractor = NatureCNN(input_channels=input_channels, features_dim=features_dim)

        # Bottleneck for sensor prediction
        self.bottleneck = nn.Sequential(
            nn.Linear(features_dim, bottleneck_dim),
            nn.ReLU()
        )
        self.sensor_predictor = nn.Linear(bottleneck_dim, sensor_dim)

        # Actor: only camera features
        self.actor_mean = nn.Linear(features_dim, action_space.shape[0])
        self.actor_logstd = nn.Parameter(torch.ones(action_space.shape[0]) * -0.5)

        # Critic: camera features + sensor vector
        self.critic = nn.Sequential(
            nn.Linear(features_dim + sensor_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )

    def preprocess_camera(self, x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 3:
            x = x.unsqueeze(1)
        return x.float()

    def preprocess_sensor(self, x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        return x.float()

    def get_value(self, camera, sensor):
        cam = self.preprocess_camera(camera)
        sensor = self.preprocess_sensor(sensor)
        features = self.features_extractor(cam / 255.0)
        critic_input = torch.cat([features, sensor], dim=-1)
        return self.critic(critic_input)

    def get_action_and_value(self, camera, sensor=None, action=None):
        cam = self.preprocess_camera(camera)
        features = self.features_extractor(cam / 255.0)
        mean = torch.sigmoid(self.actor_mean(features))
        std = self.actor_logstd.exp().expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        action = torch.clamp(action, 0.0, 1.0)
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)

        # Bottleneck prediction
        bottleneck_features = self.bottleneck(features)
        sensor_pred = self.sensor_predictor(bottleneck_features)

        # Critic needs sensor input
        value = None
        if sensor is not None:
            sensor = self.preprocess_sensor(sensor)
            critic_input = torch.cat([features, sensor], dim=-1)
            value = self.critic(critic_input)
        return action, logprob, entropy, value, sensor_pred