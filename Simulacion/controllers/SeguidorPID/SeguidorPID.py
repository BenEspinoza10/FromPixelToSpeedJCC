import sys

import os

directorio_actual = os.path.dirname(os.path.abspath(__file__))

directorio_padre = os.path.dirname(directorio_actual)

sys.path.append(directorio_padre)

from RobotEnv import RobotEnv

def pid(pos):
    error = pos - 0
    global integral
    global prev_error
    integral += error
    derivative = error - prev_error

    correction = Kp * error + Ki * integral + Kd * derivative
    prev_error = error

    left_speed = 0.7 + correction
    right_speed = 0.7 - correction

    return (left_speed, right_speed)        

env = RobotEnv(node_name="Velocista0",track_points_name=None, max_episode_steps=50000,base_speed=50)

# Controlador PID
Kp, Ki, Kd = 0.03, 0.0001, 0.007 
integral = 0
prev_error = 0
pos = 0
done = False
start_time = env.getTime()  
observation,info = env.reset()

step=0
while done == False:  
    pos = observation["processed_pos"]  
    
    action = pid(pos)     
    print("posicion es:",pos, "accion es:",action) 
    observation, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        done = True        
    
    lap_time = env.getTime() - start_time    
    step += 1   
        
if info['is_finished_lap']:
    observation, reward, terminated, truncated, info = env.step((0,0))
    print("El robot completó el circuito.")
    print("tiempo obtenido: ",lap_time)    
else:
    print("El robot no completó el circuito.")