# From Pixel to Speed: Deep Reinforcement Learning for Vision-Based Line-Following Robots

This README collects supplementary figures that were not included in the main paper. The plots show training results for PPO-Direct and PPO-PID across different robot sizes and environments.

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