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
        features_dim = observation_space.shape[0]                
                
        num_actions = action_space.shape[0] if hasattr(action_space, "shape") else action_space.n

        #self.actor_mean = nn.Linear(features_dim, num_actions)
        
        #Esta es mi versión propia
        self.actor_mean = nn.Sequential(
            nn.Linear(features_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_actions)
        )
        self.actor_logstd = nn.Parameter(torch.ones(num_actions) * -0.5)  # Tune this value as needed
        
        #Esta es mi versión propia
        self.critic = nn.Sequential(
            nn.Linear(features_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

        #self.critic = nn.Linear(features_dim, 1) #Esta es la versión de Stable Baselines

    def preprocess(self, x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 3:
            x = x.unsqueeze(1)
        return x.float()

    def get_value(self, x):        
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        x = self.preprocess(x)
        mean = torch.tanh(self.actor_mean(x))  # Changed sigmoid to tanh
        std = self.actor_logstd.exp().expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        action = torch.clamp(action, -1.0, 1.0)  # Changed clamp range to [-1, 1]
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.critic(x)
        return action, logprob, entropy, value

    def forward(self, x):
        x = self.preprocess(x)
        mean = torch.tanh(self.actor_mean(x))  # Changed sigmoid to tanh        
        std = self.actor_logstd.exp().expand_as(mean)
        dist = Normal(mean, std)
        action = mean  # For deterministic output
        value = self.critic(x)
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, value, logprob, entropy
    
class PIDPPO:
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
                 model_name='PPO'):  # <-- Add this flag

        self.env = env
        self.policy = policy.to(device)
        self.device = device        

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
        self.best_lap_time = float('inf')

        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr, eps=1e-5)

        # Observation shape for camera only
        obs_shape = env.observation_space.spaces["pid"].shape

        self.obs = torch.zeros((self.n_steps, self.num_envs) + obs_shape).to(device)
        self.actions = torch.zeros((self.n_steps, self.num_envs) + env.action_space.shape).to(device)
        self.logprobs = torch.zeros((self.n_steps, self.num_envs)).to(device)
        self.rewards = torch.zeros((self.n_steps, self.num_envs)).to(device)
        self.dones = torch.zeros((self.n_steps, self.num_envs)).to(device)
        self.values = torch.zeros((self.n_steps, self.num_envs)).to(device) 

    
    

    def _collect_rollouts(self, next_obs, next_done):
        for step in range(self.n_steps):
            obs_for_policy = torch.Tensor(next_obs).to(self.device)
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
                if info.get("is_finished_lap", False) and info.get("lap_time", 0) > 0:
                    if info["lap_time"] < self.best_lap_time:
                        self._save_model(self.model_name)
                        self.best_lap_time = info["lap_time"]
                        print(f"Nuevo mejor tiempo de vuelta: {self.best_lap_time:.2f} segundos. Modelo guardado como '{self.model_name}'")
                next_obs_raw, _ = self.env.reset()

            next_obs = next_obs_raw["pid_state"]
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
        b_obs = self.obs.reshape((-1,) + self.env.observation_space.spaces["pid"].shape)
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
        torch.save(self.policy.state_dict(), f"Models/{path}")
        print(f"Modelo guardado en {path}")

    def save_model(self,path='ppo_model.pt'):
        self._save_model(path=path)
        print(f"Modelo guardado como {path}")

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
        next_obs = next_obs_raw["pid_state"]
        next_done = torch.zeros(self.num_envs).to(self.device)

        start_time = time.time()

        for update in range(1, num_updates + 1):
            next_obs, next_done = self._collect_rollouts(next_obs, next_done)
            self._train(next_obs, next_done)            

            if save_every is not None and update % save_every == 0:
                self._save_model(save_path)

        if self.best_lap_time == float('inf'):
            print("Entrenamiento completado. No se completó ninguna vuelta válida.")
        else:
            print(f"Entrenamiento completado. El mejor tiempo fue {self.best_lap_time:.2f} segundos.")

        self.env.close()