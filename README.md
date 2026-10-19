# From Pixel to Speed: Deep Reinforcement Learning for Vision-Based Line-Following Robots


## Experimental setup

This repository contains the code used to train and evaluate the agents in this work. Everything needed to reproduce the experiments is inside the `Simulacion` folder, which holds the Webots R2023b worlds and the Python controllers.

### Repository structure

| Path | Content |
|---|---|
| `Simulacion/worlds/` | Training tracks (`SimpleTrack`, `NormalTrack`, `ComplexTrack`) and test tracks (`Test2023`, `Test2024`), one world per robot size (`_7cm` to `_12cm`). |
| `Simulacion/controllers/RobotEnv.py` | Gymnasium environment that wraps the Webots robot (sensors, camera processing, reward, termination). |
| `Simulacion/controllers/SeguidorPPO/` | PPO-Direct agent (`PPO.py`) and its parallel trainer (`shared_ppo_trainer.py`). |
| `Simulacion/controllers/SeguidorPIDPPO/` | PPO-PID agent (`PIDPPO.py`) and its parallel trainer (`shared_pidppo_trainer.py`). |
| `Simulacion/controllers/TestSeguidorPPO/`, `TestSeguidorPIDPPO/` | Scripts to evaluate trained models. |
| `Simulacion/controllers/TrackPoints/` | Reference points of each track, used to measure progress and validate laps. |

### Robot and sensors

The robot is a differential-drive line follower with a front camera and an array of 10 infrared sensors. Six robot sizes (7 cm to 12 cm) are evaluated; they differ in chassis length, i.e. how far ahead of the wheel axle the camera and the sensor bar are mounted.

- **Camera:** 522×368 RGB image with a 1.6 rad field of view. Each frame is converted to grayscale, binarized with a fixed threshold (200) to isolate the white line, and resized to 96×96 pixels.
- **Infrared sensors:** they are not part of the policy input. They are only used to compute the reward (line-position error) and to detect when the robot leaves the line.

### Tracks and episodes

Training is performed on three tracks of increasing difficulty: Simple, Normal and Complex. An episode ends when:

- the robot leaves the line (no infrared sensor detects it),
- the robot reaches the finish point, or
- the episode reaches 5000 steps.

A lap only counts as valid if the robot has travelled a minimum number of track reference points, which prevents shortcuts from being counted as completed laps.

### Agents

- **PPO-Direct:** a Nature-CNN encoder (3 convolutional layers followed by a 512-unit linear layer) processes the 96×96 binarized image. The policy outputs two velocity multipliers in [0, 1], one per wheel, which are scaled by the base speed (20 rad/s).
- **PPO-PID:** the policy receives the line error measured from the camera and its first and second differences, `[e, Δe, Δ²e]`. A small MLP (64-32-16 units) outputs the gains (Kp, Ki, Kd) of an incremental PID controller, which then sets the wheel speeds around a base speed of 50 rad/s.

### Training procedure

Each training run launches three Webots instances in parallel (one per training track) in fast mode without rendering. Every instance collects a rollout with the current policy, the rollouts are merged, and a single shared model is updated. Each configuration (algorithm × robot size) was trained 5 times with independent runs, and the curves in the results show the mean and standard deviation over these runs.

| Hyperparameter | PPO-Direct | PPO-PID |
|---|---|---|
| Rollout length | 256 | 256 |
| Learning rate | 1e-4 | 1e-4 |
| Discount factor (γ) | 0.9 | 0.9 |
| GAE λ | 0.95 | 0.95 |
| Clip coefficient | 0.2 | 0.2 |
| Entropy coefficient | 0.02 | 0.01 |



### Running the experiments

1. Install [Webots R2023b](https://cyberbotics.com/) and set the `WEBOTS_HOME` environment variable to its installation folder.
2. Install the Python dependencies: `torch`, `gymnasium`, `numpy`, `pandas`, `openpyxl` and `opencv-python`.
3. Choose the robot size (`cm_value`), the base port and the base speed in the `__main__` block of the trainer, then run it:

```bash
cd Simulacion/controllers/SeguidorPPO
python shared_ppo_trainer.py
```

The trainer starts the Webots instances on its own. It saves the final model as `Model_<experiment>_final.pt`, the best model for each track as `BestModel_<experiment>_env<i>.pt`, and the per-episode reward, length and lap time in `Data/<experiment>_<track>data.csv`.


## Complete results

Also, this README collects supplementary figures that were not included in the main paper. The plots show training results for PPO-Direct and PPO-PID across different robot sizes and environments.

Each table is organized with robot sizes in rows and environments in columns. Separate tables are provided for reward and lap time, with mean curves shown in black and shaded bands indicating standard deviation over five runs.

### PPO-Direct

#### Reward

This figure shows the training curve representing total reward per episode. Each column correspond to each environment, and the rows each robot size. The black line corresponds to the mean of 5 runs and the grey band indicates the standar deviation

| Size | Simple | Normal | Complex |
|---|---|---|---|
| 7cm | ![PPO 7cm Simple](GraficosPaper/PPO_7cm_envSimple_Recompensa_BINARIZED_TRUE_.png) | ![PPO 7cm Normal](GraficosPaper/PPO_7cm_envNormal_Recompensa_BINARIZED_TRUE_.png) | ![PPO 7cm Complex](GraficosPaper/PPO_7cm_envComplex_Recompensa_BINARIZED_TRUE_.png) |
| 8cm | ![PPO 8cm Simple](GraficosPaper/PPO_8cm_envSimple_Recompensa_BINARIZED_TRUE_.png) | ![PPO 8cm Normal](GraficosPaper/PPO_8cm_envNormal_Recompensa_BINARIZED_TRUE_.png) | ![PPO 8cm Complex](GraficosPaper/PPO_8cm_envComplex_Recompensa_BINARIZED_TRUE_.png) |
| 9cm | ![PPO 9cm Simple](GraficosPaper/PPO_9cm_envSimple_Recompensa_BINARIZED_TRUE_.png) | ![PPO 9cm Normal](GraficosPaper/PPO_9cm_envNormal_Recompensa_BINARIZED_TRUE_.png) | ![PPO 9cm Complex](GraficosPaper/PPO_9cm_envComplex_Recompensa_BINARIZED_TRUE_.png) |
| 10cm | ![PPO 10cm Simple](GraficosPaper/PPO_10cm_envSimple_Recompensa_BINARIZED_TRUE_.png) | ![PPO 10cm Normal](GraficosPaper/PPO_10cm_envNormal_Recompensa_BINARIZED_TRUE_.png) | ![PPO 10cm Complex](GraficosPaper/PPO_10cm_envComplex_Recompensa_BINARIZED_TRUE_.png) |
| 11cm | ![PPO 11cm Simple](GraficosPaper/PPO_11cm_envSimple_Recompensa_BINARIZED_TRUE_.png) | ![PPO 11cm Normal](GraficosPaper/PPO_11cm_envNormal_Recompensa_BINARIZED_TRUE_.png) | ![PPO 11cm Complex](GraficosPaper/PPO_11cm_envComplex_Recompensa_BINARIZED_TRUE_.png) |
| 12cm | ![PPO 12cm Simple](GraficosPaper/PPO_12cm_envSimple_Recompensa_BINARIZED_TRUE_.png) | ![PPO 12cm Normal](GraficosPaper/PPO_12cm_envNormal_Recompensa_BINARIZED_TRUE_.png) | ![PPO 12cm Complex](GraficosPaper/PPO_12cm_envComplex_Recompensa_BINARIZED_TRUE_.png) |

#### Lap Time

This figure shows the training curve representing lap time per episode. Each column correspond to each environment, and the rows each robot size. The black line corresponds to the mean of 5 runs and the grey band indicates the standar deviation

| Size | Simple | Normal | Complex |
|---|---|---|---|
| 7cm | ![PPO 7cm Simple Tiempo](GraficosPaper/PPO_7cm_envSimple_Tiempo_BINARIZED_TRUE_.png) | ![PPO 7cm Normal Tiempo](GraficosPaper/PPO_7cm_envNormal_Tiempo_BINARIZED_TRUE_.png) | ![PPO 7cm Complex Tiempo](GraficosPaper/PPO_7cm_envComplex_Tiempo_BINARIZED_TRUE_.png) |
| 8cm | ![PPO 8cm Simple Tiempo](GraficosPaper/PPO_8cm_envSimple_Tiempo_BINARIZED_TRUE_.png) | ![PPO 8cm Normal Tiempo](GraficosPaper/PPO_8cm_envNormal_Tiempo_BINARIZED_TRUE_.png) | ![PPO 8cm Complex Tiempo](GraficosPaper/PPO_8cm_envComplex_Tiempo_BINARIZED_TRUE_.png) |
| 9cm | ![PPO 9cm Simple Tiempo](GraficosPaper/PPO_9cm_envSimple_Tiempo_BINARIZED_TRUE_.png) | ![PPO 9cm Normal Tiempo](GraficosPaper/PPO_9cm_envNormal_Tiempo_BINARIZED_TRUE_.png) | ![PPO 9cm Complex Tiempo](GraficosPaper/PPO_9cm_envComplex_Tiempo_BINARIZED_TRUE_.png) |
| 10cm | ![PPO 10cm Simple Tiempo](GraficosPaper/PPO_10cm_envSimple_Tiempo_BINARIZED_TRUE_.png) | ![PPO 10cm Normal Tiempo](GraficosPaper/PPO_10cm_envNormal_Tiempo_BINARIZED_TRUE_.png) | ![PPO 10cm Complex Tiempo](GraficosPaper/PPO_10cm_envComplex_Tiempo_BINARIZED_TRUE_.png) |
| 11cm | ![PPO 11cm Simple Tiempo](GraficosPaper/PPO_11cm_envSimple_Tiempo_BINARIZED_TRUE_.png) | ![PPO 11cm Normal Tiempo](GraficosPaper/PPO_11cm_envNormal_Tiempo_BINARIZED_TRUE_.png) | ![PPO 11cm Complex Tiempo](GraficosPaper/PPO_11cm_envComplex_Tiempo_BINARIZED_TRUE_.png) |
| 12cm | ![PPO 12cm Simple Tiempo](GraficosPaper/PPO_12cm_envSimple_Tiempo_BINARIZED_TRUE_.png) | ![PPO 12cm Normal Tiempo](GraficosPaper/PPO_12cm_envNormal_Tiempo_BINARIZED_TRUE_.png) | ![PPO 12cm Complex Tiempo](GraficosPaper/PPO_12cm_envComplex_Tiempo_BINARIZED_TRUE_.png) |

### PPO-PID

#### Reward

This figure shows the training curve representing total reward per episode. Each column correspond to each environment, and the rows each robot size. The black line corresponds to the mean of 5 runs and the grey band indicates the standar deviation

| Size | Simple | Normal | Complex |
|---|---|---|---|
| 7cm | ![PIDPPO 7cm Simple](GraficosPaper/PIDPPO_7cm_envSimple_Recompensa_BINARIZED_TRUE_.png) | ![PIDPPO 7cm Normal](GraficosPaper/PIDPPO_7cm_envNormal_Recompensa_BINARIZED_TRUE_.png) | ![PIDPPO 7cm Complex](GraficosPaper/PIDPPO_7cm_envComplex_Recompensa_BINARIZED_TRUE_.png) |
| 8cm | ![PIDPPO 8cm Simple](GraficosPaper/PIDPPO_8cm_envSimple_Recompensa_BINARIZED_TRUE_.png) | ![PIDPPO 8cm Normal](GraficosPaper/PIDPPO_8cm_envNormal_Recompensa_BINARIZED_TRUE_.png) | ![PIDPPO 8cm Complex](GraficosPaper/PIDPPO_8cm_envComplex_Recompensa_BINARIZED_TRUE_.png) |
| 9cm | ![PIDPPO 9cm Simple](GraficosPaper/PIDPPO_9cm_envSimple_Recompensa_BINARIZED_TRUE_.png) | ![PIDPPO 9cm Normal](GraficosPaper/PIDPPO_9cm_envNormal_Recompensa_BINARIZED_TRUE_.png) | ![PIDPPO 9cm Complex](GraficosPaper/PIDPPO_9cm_envComplex_Recompensa_BINARIZED_TRUE_.png) |
| 10cm | ![PIDPPO 10cm Simple](GraficosPaper/PIDPPO_10cm_envSimple_Recompensa_BINARIZED_TRUE_.png) | ![PIDPPO 10cm Normal](GraficosPaper/PIDPPO_10cm_envNormal_Recompensa_BINARIZED_TRUE_.png) | ![PIDPPO 10cm Complex](GraficosPaper/PIDPPO_10cm_envComplex_Recompensa_BINARIZED_TRUE_.png) |
| 11cm | ![PIDPPO 11cm Simple](GraficosPaper/PIDPPO_11cm_envSimple_Recompensa_BINARIZED_TRUE_.png) | ![PIDPPO 11cm Normal](GraficosPaper/PIDPPO_11cm_envNormal_Recompensa_BINARIZED_TRUE_.png) | ![PIDPPO 11cm Complex](GraficosPaper/PIDPPO_11cm_envComplex_Recompensa_BINARIZED_TRUE_.png) |
| 12cm | ![PIDPPO 12cm Simple](GraficosPaper/PIDPPO_12cm_envSimple_Recompensa_BINARIZED_TRUE_.png) | ![PIDPPO 12cm Normal](GraficosPaper/PIDPPO_12cm_envNormal_Recompensa_BINARIZED_TRUE_.png) | ![PIDPPO 12cm Complex](GraficosPaper/PIDPPO_12cm_envComplex_Recompensa_BINARIZED_TRUE_.png) |

#### Lap Time

This figure shows the training curve representing lap time per episode. Each column correspond to each environment, and the rows each robot size. The black line corresponds to the mean of 5 runs and the grey band indicates the standar deviation

| Size | Simple | Normal | Complex |
|---|---|---|---|
| 7cm | ![PIDPPO 7cm Simple Tiempo](GraficosPaper/PIDPPO_7cm_envSimple_Tiempo_BINARIZED_TRUE_.png) | ![PIDPPO 7cm Normal Tiempo](GraficosPaper/PIDPPO_7cm_envNormal_Tiempo_BINARIZED_TRUE_.png) | ![PIDPPO 7cm Complex Tiempo](GraficosPaper/PIDPPO_7cm_envComplex_Tiempo_BINARIZED_TRUE_.png) |
| 8cm | ![PIDPPO 8cm Simple Tiempo](GraficosPaper/PIDPPO_8cm_envSimple_Tiempo_BINARIZED_TRUE_.png) | ![PIDPPO 8cm Normal Tiempo](GraficosPaper/PIDPPO_8cm_envNormal_Tiempo_BINARIZED_TRUE_.png) | ![PIDPPO 8cm Complex Tiempo](GraficosPaper/PIDPPO_8cm_envComplex_Tiempo_BINARIZED_TRUE_.png) |
| 9cm | ![PIDPPO 9cm Simple Tiempo](GraficosPaper/PIDPPO_9cm_envSimple_Tiempo_BINARIZED_TRUE_.png) | ![PIDPPO 9cm Normal Tiempo](GraficosPaper/PIDPPO_9cm_envNormal_Tiempo_BINARIZED_TRUE_.png) | ![PIDPPO 9cm Complex Tiempo](GraficosPaper/PIDPPO_9cm_envComplex_Tiempo_BINARIZED_TRUE_.png) |
| 10cm | ![PIDPPO 10cm Simple Tiempo](GraficosPaper/PIDPPO_10cm_envSimple_Tiempo_BINARIZED_TRUE_.png) | ![PIDPPO 10cm Normal Tiempo](GraficosPaper/PIDPPO_10cm_envNormal_Tiempo_BINARIZED_TRUE_.png) | ![PIDPPO 10cm Complex Tiempo](GraficosPaper/PIDPPO_10cm_envComplex_Tiempo_BINARIZED_TRUE_.png) |
| 11cm | ![PIDPPO 11cm Simple Tiempo](GraficosPaper/PIDPPO_11cm_envSimple_Tiempo_BINARIZED_TRUE_.png) | ![PIDPPO 11cm Normal Tiempo](GraficosPaper/PIDPPO_11cm_envNormal_Tiempo_BINARIZED_TRUE_.png) | ![PIDPPO 11cm Complex Tiempo](GraficosPaper/PIDPPO_11cm_envComplex_Tiempo_BINARIZED_TRUE_.png) |
| 12cm | ![PIDPPO 12cm Simple Tiempo](GraficosPaper/PIDPPO_12cm_envSimple_Tiempo_BINARIZED_TRUE_.png) | ![PIDPPO 12cm Normal Tiempo](GraficosPaper/PIDPPO_12cm_envNormal_Tiempo_BINARIZED_TRUE_.png) | ![PIDPPO 12cm Complex Tiempo](GraficosPaper/PIDPPO_12cm_envComplex_Tiempo_BINARIZED_TRUE_.png) |

## Ablations

This figure shows the ablation procces done to the 7cm robot and the PPO-Direct model

### 7cm without binarization

#### Reward

This figure shows the reward training curves for the 7cm robot without the binarization step. The three plots correspond to the simple, normal, and complex environments.

| Size | Simple | Normal | Complex |
|---|---|---|---|
| 7cm | ![7cm Simple Reward](GraficosPaper/PPO_7cm_envSimple_Recompensa_BINARIZED_FALSE_OLD_REWARD_.png) | ![7cm Normal Reward](GraficosPaper/PPO_7cm_envNormal_Recompensa_BINARIZED_FALSE_OLD_REWARD_.png) | ![7cm Complex Reward](GraficosPaper/PPO_7cm_envComplex_Recompensa_BINARIZED_FALSE_OLD_REWARD_.png) |

#### Lap Time

This figure shows the lap time training curves for the 7cm robot without the binarization step. The three plots correspond to the simple, normal, and complex environments.

| Size | Simple | Normal | Complex |
|---|---|---|---|
| 7cm | ![7cm Simple Time](GraficosPaper/PPO_7cm_envSimple_Tiempo_BINARIZED_FALSE_OLD_REWARD_.png) | ![7cm Normal Time](GraficosPaper/PPO_7cm_envNormal_Tiempo_BINARIZED_FALSE_OLD_REWARD_.png) | ![7cm Complex Time](GraficosPaper/PPO_7cm_envComplex_Tiempo_BINARIZED_FALSE_OLD_REWARD_.png) |

### 7cm with modified reward function

#### Reward

This figure shows the reward training curves for the 7cm robot with the modified reward function. The three plots correspond to the simple, normal, and complex environments.

| Size | Simple | Normal | Complex |
|---|---|---|---|
| 7cm | ![7cm Simple Reward](GraficosPaper/PPO_7cm_envSimple_Recompensa_BINARIZED_TRUE_NEW_REWARD_.png) | ![7cm Normal Reward](GraficosPaper/PPO_7cm_envNormal_Recompensa_BINARIZED_TRUE_NEW_REWARD_.png) | ![7cm Complex Reward](GraficosPaper/PPO_7cm_envComplex_Recompensa_BINARIZED_TRUE_NEW_REWARD_.png) |

#### Lap Time

This figure shows the lap time training curves for the 7cm robot with the modified reward function. The three plots correspond to the simple, normal, and complex environments.

| Size | Simple | Normal | Complex |
|---|---|---|---|
| 7cm | ![7cm Simple Time](GraficosPaper/PPO_7cm_envSimple_Tiempo_BINARIZED_TRUE_NEW_REWARD_.png) | ![7cm Normal Time](GraficosPaper/PPO_7cm_envNormal_Tiempo_BINARIZED_TRUE_NEW_REWARD_.png) | ![7cm Complex Time](GraficosPaper/PPO_7cm_envComplex_Tiempo_BINARIZED_TRUE_NEW_REWARD_.png) |