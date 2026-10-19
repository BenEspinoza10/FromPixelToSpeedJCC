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
        
        #Esta es mi versión propia
        '''self.actor_mean = nn.Sequential(
            nn.Linear(features_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_actions)
        )'''
        self.actor_logstd = nn.Parameter(torch.ones(num_actions) * -0.5)  # Tune this value as needed
        
        #Esta es mi versión propia
        '''self.critic = nn.Sequential(
            nn.Linear(features_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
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

    def forward(self, x):            
        x = self.preprocess(x)            
        features = self.features_extractor(x / 255.0)
        mean = torch.sigmoid(self.actor_mean(features))
        std = self.actor_logstd.exp().expand_as(mean)
        dist = Normal(mean, std)
        action = mean  # For ONNX, deterministic output (use mean)        
        value = self.critic(features)        
        return action, value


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
                 model_name='PPO',
                 num_envs=1,
                 state_space=None,
                 action_space=None,
                 use_simulated_annealing=False,
                 lr_min=None,
                 lr_max=None,
                 sa_initial_temperature=1.0,
                 sa_cooling_rate=0.95,
                 sa_perturbation_scale=0.10):
        
        self.policy = policy.to(device)
        self.device = device
        self.use_camera_only = use_camera_only

        # Hiperparámetros
        self.lr = learning_rate
        self.n_steps = n_steps
        self.num_envs = num_envs  # Single env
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
        self.best_lap_time = float('inf')

        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr, eps=1e-5)

        self.use_simulated_annealing = use_simulated_annealing
        self.lr_min = lr_min if lr_min is not None else self.lr * 0.1
        self.lr_max = lr_max if lr_max is not None else self.lr * 10.0
        if self.lr_min <= 0 or self.lr_max < self.lr_min:
            raise ValueError("lr_min y lr_max deben ser positivos y lr_min <= lr_max")
        self.sa_temperature = sa_initial_temperature
        self.sa_cooling_rate = sa_cooling_rate
        self.sa_perturbation_scale = sa_perturbation_scale
        self.sa_best_reward = None
                
        self.state_space = state_space
        self.action_space = action_space
        obs_shape = self.state_space.shape

        self.obs = torch.zeros((self.n_steps, self.num_envs) + obs_shape).to(device)
        self.actions = torch.zeros((self.n_steps, self.num_envs) + action_space.shape).to(device)
        self.logprobs = torch.zeros((self.n_steps, self.num_envs)).to(device)
        self.rewards = torch.zeros((self.n_steps, self.num_envs)).to(device)
        self.dones = torch.zeros((self.n_steps, self.num_envs)).to(device)
        self.values = torch.zeros((self.n_steps, self.num_envs)).to(device)

    def _update_learning_rate_with_simulated_annealing(self):
        """Propone y acepta un learning rate al final de cada rollout."""
        #Por el momento me quedaré con actualizacion por la media de las recompensas pero queda pendiente investigar otras alternativas
        reward = self.rewards.mean().item()
        current_lr = self.optimizer.param_groups[0]['lr']
        proposed_lr = current_lr * np.exp(np.random.uniform(
            -self.sa_perturbation_scale, self.sa_perturbation_scale
        ))
        proposed_lr = float(np.clip(proposed_lr, self.lr_min, self.lr_max))

        if self.sa_best_reward is None:
            accept = True
        else:
            reward_delta = reward - self.sa_best_reward
            acceptance_probability = np.exp(
                min(0.0, reward_delta / max(self.sa_temperature, 1e-12))
            )
            accept = reward_delta >= 0 or np.random.random() < acceptance_probability

        if accept:
            for param_group in self.optimizer.param_groups:
                print(f"Actualizando learning rate de {param_group['lr']:.6f} a {proposed_lr:.6f} con recompensa promedio {reward:.4f}")
                param_group['lr'] = proposed_lr
            if self.sa_best_reward is None or reward > self.sa_best_reward:
                self.sa_best_reward = reward

        self.sa_temperature *= self.sa_cooling_rate
        self.lr = self.optimizer.param_groups[0]['lr']

    def _extract_obs(self, obs):
        # Extract camera observation if needed
        if self.use_camera_only:
            if isinstance(obs, dict):
                return obs["camera"]
            return obs
        return obs    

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
        b_obs = self.obs.reshape((-1,) + self.state_space.shape)
        b_logprobs = self.logprobs.reshape(-1)
        b_actions = self.actions.reshape((-1,) + self.action_space.shape)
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

        if self.use_simulated_annealing:
            self._update_learning_rate_with_simulated_annealing()
    
    def _save_model(self, path="ppo_model.pt"):
        """Guarda el modelo actual en el archivo especificado."""
        torch.save(self.policy.state_dict(), f"Models/{path}")
        print(f"Modelo guardado en {path}")

    def save_model(self,path='ppo_model.pt'):
        self._save_model(path=path)
        print(f"Modelo guardado como {path}")

    def load_model(self, path='ppo_model.pt'):
        """Carga los pesos del modelo desde el archivo especificado."""
        self.policy.load_state_dict(torch.load(path, map_location=self.device))
        print(f"Modelo cargado desde {path}")    