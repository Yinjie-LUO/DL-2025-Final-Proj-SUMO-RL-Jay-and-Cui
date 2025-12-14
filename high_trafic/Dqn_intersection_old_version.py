# Step 1: Add modules to provide access to specific libraries and functions
import os  # Module provides functions to handle file paths, directories, environment variables
import sys  # Module provides access to Python-specific system parameters and functions
import random
import numpy as np
import matplotlib.pyplot as plt  # Visualization
import pandas as pd


# Step 1.1: (Additional) Imports for Deep Q-Learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Step 2: Establish path to SUMO (SUMO_HOME)
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

# Step 3: Add Traci module to provide access to specific libraries and functions
import traci  # Static network information (such as reading and analyzing network files)

# Step 4: Define Sumo configuration
Sumo_config = [
    'sumo-gui',
    '-c', 'intersection.sumocfg',
    '--net-file', 'intersection.net.xml',
    '--route-files', 'intersection.rou.xml',
    '--additional-files', 'intersection.add.xml',
    '--output-prefix', 'output_',
    
    '--begin', '0',                     # second when start data collection
    '--end', '600',                     # second when end data collection
    
    '--fcd-output', 'output_FCD/FCD.xml',
    '--fcd-output.signals', 'true',
    '--fcd-output.distance', 'true',
    '--fcd-output.acceleration', 'true',
    '--fcd-output.geo', 'false',
    
    '--step-length', '0.5',             # second / time step
    '--delay', '50',                   # delay(ms) / time step
    '--lateral-resolution', '0',
    '--start',
    '--quit-on-end'
]

# Step 5: Open connection between SUMO and Traci
traci.start(Sumo_config)
traci.gui.setSchema("View #0", "real world")
#traci.gui.setSchema("View #0", "real world")

# -------------------------
# Step 6: Define Variables
# -------------------------

# Variables for RL State (queue lengths from detectors and current phase)
q_EB_0 = q_EB_1 = q_EB_2 = 0
q_WB_0 = q_WB_1 = q_WB_2 =0
q_SB_0 = q_SB_1 = q_SB_2 = 0
q_NB_0 = q_NB_1 = q_NB_2 = 0
current_phase = 0

# ---- Reinforcement Learning Hyperparameters ----
TOTAL_STEPS = 20000    # The total number of simulation steps for continuous (online) training.

ALPHA = 0.1            # Learning rate (α) between[0, 1]    #If α = 1, you fully replace the old Q-value with the newly computed estimate.
                                                            #If α = 0, you ignore the new estimate and never update the Q-value.
GAMMA = 0.9            # Discount factor (γ) between[0, 1]  #If γ = 0, the agent only cares about the reward at the current step (no future rewards).
                                                            #If γ = 1, the agent cares equally about current and future rewards, looking at long-term gains.
EPSILON = 0.1          # Exploration rate (ε) between[0, 1] #If ε = 0 means very greedy, if=1 means very random

ACTIONS = [0, 1]       # The discrete action space (0 = keep phase, 1 = switch phase)




# ---- Additional Stability Parameters ----
MIN_GREEN_STEPS = 100
last_switch_step = -MIN_GREEN_STEPS

# -------------------------
# Step 7: Define Functions
# -------------------------

def build_model(state_size, action_size):
    """
    Build a simple feedforward neural network that approximates Q-values.
    """
    model = keras.Sequential()                                 # Feedforward neural network
    model.add(layers.Input(shape=(state_size,)))               # Input layer
    model.add(layers.Dense(24, activation='relu'))             # First hidden layer
    model.add(layers.Dense(24, activation='relu'))             # Second hidden layer
    model.add(layers.Dense(action_size, activation='linear'))  # Output layer
    model.compile(
        loss='mse',
        optimizer=keras.optimizers.Adam(learning_rate=0.001)
    )
    return model

def to_array(state_tuple):
    """
    Convert the state tuple into a NumPy array for neural network input.
    """
    return np.array(state_tuple, dtype=np.float32).reshape((1, -1))

    # Create the DQN model
state_size = 7   # (q_EB_0, q_EB_1, q_EB_2, q_SB_0, q_SB_1, q_SB_2, current_phase)
action_size = len(ACTIONS)
dqn_model = build_model(state_size, action_size)

def get_max_Q_value_of_state(s): #1. Objective Function
    state_array = to_array(s)
    Q_values = dqn_model.predict(state_array, verbose=0)[0]  # shape: (action_size,)
    return np.max(Q_values)

# def get_reward(state): #2. Constraint 2 
#     """
#     Simple reward function:
#     Negative of total queue length to encourage shorter queues.
#     """
#     total_queue = sum(state[:-1])  # Exclude the current_phase element
#     reward = -float(total_queue)
#     return reward


# prev_total_queue = 0  
# def get_reward(state):
#     """
#     Delta reward using global prev_total_queue.
#     Reward = 上一步队列长度 - 当前队列长度
#     """
#     global prev_total_queue

#     # 当前总队列长度
#     current_total_queue = sum(state[:-1])

#     # 计算 delta reward 正数表示排队数减少
#     reward = float(prev_total_queue - current_total_queue)

#     # 更新全局 prev_total_queue
#     prev_total_queue = current_total_queue

#     return reward

# def get_reward(state):
#     """
#     Method 3: Sum + Max Penalty
#     Ensures total efficiency while strictly punishing the worst lane.
#     """
#     queues = state[:-1]
    
#     total_queue = sum(queues)
#     max_queue = max(queues) # 找到排队最长的那条道
    
#     # alpha 是权重系数，例如 0.5，根据需要调整
#     alpha = 4 # 总共六个车道数据
#     # total_queue = 0 # 不用总数了，max更重要
#     reward = -float(total_queue + alpha * max_queue)
#     # reward = -float(alpha * max_queue)
    
#     return reward

def get_reward(state):
    queues = state[:-1]
    total_queue = sum(queues)
    max_queue = max(queues)
    # variance_queue = np.var(queues)  # 方差衡量公平性
    
    alpha = 1  # 车辆总数权重
    beta = 5   # 最大队列权重
    gamma = 30 # 公平性权重，需调节
    fairness_index = (np.sum(queues)**2) / (len(queues) * np.sum(np.square(queues)))
    
    reward = - (alpha * total_queue + beta * max_queue + gamma * fairness_index) #很奇怪，完全错误的定义跑出来竟然是对的。。。
    return reward

# def get_reward(state):
#     """
#     Method 2: Negative Sum of Squared Queues
#     Penalizes long queues more heavily, promoting fairness and preventing spillover.
#     """
#     queues = state[:-1]
    
#     # 平方和
#     sum_squared = sum([q**2 for q in queues])
    
#     reward = -float(sum_squared)
    
#     return reward

def get_state():  #3.& 4. Constraint 3 & 4
    global q_EB_0, q_EB_1, q_EB_2, q_WB_0, q_WB_1, q_WB_2, q_SB_0, q_SB_1, q_SB_2, q_NB_0, q_NB_1, q_NB_2, current_phase

    # Traffic light ID
    traffic_light_id = "Node5"
    
    # Get queue lengths from each detector
    q_EB_0 = get_queue_length("EB_0")
    q_EB_1 = get_queue_length("EB_1")
    q_EB_2 = get_queue_length("EB_2")
    
    q_WB_0 = get_queue_length("WB_0")
    q_WB_1 = get_queue_length("WB_1")
    q_WB_2 = get_queue_length("WB_2")
    
    q_SB_0 = get_queue_length("SB_0")
    q_SB_1 = get_queue_length("SB_1")
    q_SB_2 = get_queue_length("SB_2")
    
    q_NB_0 = get_queue_length("NB_0")
    q_NB_1 = get_queue_length("NB_1")
    q_NB_2 = get_queue_length("NB_2")
    
    # Traffic light ID
    traffic_light_id = "Node5"
    
    # Get current phase index
    current_phase = get_current_phase(traffic_light_id)
    
    return (q_EB_0, q_EB_1, q_EB_2, q_SB_0, q_SB_1, q_SB_2, current_phase)

def apply_action(action, tls_id="Node5"): #5. Constraint 5
    """
    Executes the chosen action on the traffic light, combining:
      - Min Green Time check
      - Switching to the next phase if allowed
    Constraint #5: Ensure at least MIN_GREEN_STEPS pass before switching again.
    """
    global last_switch_step
    
    if action == 0:
        # Do nothing (keep current phase)
        return
    
    elif action == 1:
        # Check if minimum green time has passed before switching
        if current_simulation_step - last_switch_step >= MIN_GREEN_STEPS:
            program = traci.trafficlight.getAllProgramLogics(tls_id)[0]
            num_phases = len(program.phases)
            next_phase = (get_current_phase(tls_id) + 1) % num_phases
            traci.trafficlight.setPhase(tls_id, next_phase)
            last_switch_step = current_simulation_step






def update_Q_table(old_state, action, reward, new_state): #6. Constraint 6
    """
    In DQN, we do a single-step gradient update instead of a table update.
    """
    # 1) Predict current Q-values from old_state (current state)
    old_state_array = to_array(old_state)
    Q_values_old = dqn_model.predict(old_state_array, verbose=0)[0]
    # 2) Predict Q-values for new_state to get max future Q (new state)
    new_state_array = to_array(new_state)
    Q_values_new = dqn_model.predict(new_state_array, verbose=0)[0]
    best_future_q = np.max(Q_values_new)
        
    # 3) Incorporate ALPHA to partially update the Q-value
    Q_values_old[action] = Q_values_old[action] + ALPHA * (reward + GAMMA * best_future_q - Q_values_old[action])
    
    # 4) Train (fit) the DQN on this single sample
    dqn_model.fit(old_state_array, np.array([Q_values_old]), verbose=0)

def get_action_from_policy(state): #7. Constraint 7
    """
    Epsilon-greedy strategy using the DQN's predicted Q-values.
    """
    if random.random() < EPSILON:
        return random.choice(ACTIONS)
    else:
        state_array = to_array(state)
        Q_values = dqn_model.predict(state_array, verbose=0)[0]
        return int(np.argmax(Q_values))

# def get_queue_length(detector_id): #8.Constraint 8
#     return traci.lanearea.getLastStepVehicleNumber(detector_id)

def get_queue_length(detector_id): #8.Constraint 8
    return traci.lanearea.getLastStepHaltingNumber(detector_id)

def get_current_phase(tls_id): #8.Constraint 8
    return traci.trafficlight.getPhase(tls_id)

# -------------------------
# Step 8: Fully Online Continuous Learning Loop
# -------------------------

# # Lists to record data for plotting
# step_history = []
# reward_history = []
# queue_history = []

# cumulative_reward = 0.0

# print("\n=== Starting Fully Online Continuous Learning (DQN) ===")
# for step in range(TOTAL_STEPS):
#     current_simulation_step = step  # keep this variable for apply_action usage
    
#     state = get_state()
#     action = get_action_from_policy(state)
#     apply_action(action)
    
#     traci.simulationStep()  # Advance simulation by one step
    
#     new_state = get_state()
#     reward = get_reward(new_state)
#     cumulative_reward += reward
    
#     update_Q_table(state, action, reward, new_state)
    
#     # Print Q-values for the old_state right after update
#     updated_q_vals = dqn_model.predict(to_array(state), verbose=0)[0]

#     # Record data every 100 steps
#     if step % 1 == 0:
#         updated_q_vals = dqn_model.predict(to_array(state), verbose=0)[0]
#         print(f"Step {step}, Current_State: {state}, Action: {action}, New_State: {new_state}, Reward: {reward:.2f}, Cumulative Reward: {cumulative_reward:.2f}, Q-values(current_state): {updated_q_vals}")
#         step_history.append(step)
#         reward_history.append(cumulative_reward)
#         queue_history.append(sum(new_state[:-1]))  # sum of queue lengths




# -------------------------
# Step 8: Fully Online Continuous Learning Loop (With Action Delay)
# -------------------------

# Lists to record data for plotting
step_history = []
reward_history = []
queue_history = []
current_simulation_step = 0

cumulative_reward = 0.0      # 整个训练过程的累积得分
interval_reward = 0.0        # 在 ACTION_INTERVAL 期间累积的得分

print("\n=== Starting Fully Online Continuous Learning (DQN) with Delay Handling ===")

# 初始化第一个状态和动作
state = get_state()
action = get_action_from_policy(state)
apply_action(action) # 初始动作
ACTION_INTERVAL = 30

for step in range(TOTAL_STEPS):
    current_simulation_step = step 

    # 1. 执行仿真的一步
    traci.simulationStep()
    
    # 2. 获取这一微小步的 Reward 并累加
    # 即使不决策，我们也要记录这一刻的排队惩罚
    current_instant_state = get_state()
    r = get_reward(current_instant_state)
    interval_reward += r
    cumulative_reward += r

    # 3. 判断是否到了决策时刻 (Action Interval)
    if step % ACTION_INTERVAL == 0 and step > 0:
        # A. 获取新状态 (New State)
        new_state = get_state()
        
        # B. 这里的 reward 使用过去 10 步累积的 interval_reward
        # 这样 Reward 就代表了"过去这5秒维持这个动作"的总后果
        final_reward = interval_reward 
        
        # C. 更新神经网络 (Train)
        update_Q_table(state, action, final_reward, new_state)

        # D. 记录日志
        updated_q_vals = dqn_model.predict(to_array(state), verbose=0)[0]
        print(f"Step {step}, Action: {action}, Reward(Sum): {final_reward:.2f}, Queue: {sum(new_state[:-1])}, Q-Vals: {updated_q_vals}")
        
        step_history.append(step)
        reward_history.append(cumulative_reward)
        queue_history.append(sum(new_state[:-1]))

        # E. 决策下一步 (Next Action)
        # 注意：这里我们覆盖旧的 state 和 action，为下一个 Interval 做准备
        state = new_state
        action = get_action_from_policy(state)
        
        # F. 执行动作 (Apply Action)
        apply_action(action)
        
        # G. 重置区间累积奖励
        interval_reward = 0.0



# -------------------------
# Step 9: Close connection between SUMO and Traci
# -------------------------
traci.close()

# ~~~ Print final model summary (replacing Q-table info) ~~~
print("\nOnline Training completed.")
print("DQN Model Summary:")
dqn_model.summary()

# -------------------------
# Visualization of Results
# -------------------------

# Plot Cumulative Reward over Simulation Steps
# plt.figure(figsize=(10, 6))
# plt.plot(step_history, reward_history, marker='o', linestyle='-', label="Cumulative Reward")
# plt.xlabel("Simulation Step")
# plt.ylabel("Cumulative Reward")
# plt.title("RL Training (DQN): Cumulative Reward over Steps")
# plt.legend()
# plt.grid(True)
# plt.show()

# Plot Total Queue Length over Simulation Steps
# plt.figure(figsize=(10, 6))
# plt.plot(step_history, queue_history, marker='o', linestyle='-', label="Total Queue Length")
# plt.xlabel("Simulation Step")
# plt.ylabel("Total Queue Length")
# plt.title("RL Training (DQN): Queue Length over Steps")
# plt.legend()
# plt.grid(True)
# plt.show()

# --- 设置平滑窗口大小 ---
# 窗口越大，曲线越平滑，但滞后越明显。
# 对于 10000 步的训练，建议设为 50 或 100。
window_size = 50 

# 1. 计算滑动平均
# 将 list 转换为 pandas Series 以便使用 rolling 函数
queue_series = pd.Series(queue_history)
queue_smooth = queue_series.rolling(window=window_size).mean()

# --- 开始绘图 ---
plt.figure(figsize=(10, 6))

# 2. 绘制原始数据 (Raw Data)
# 使用 alpha=0.3 让它变透明，作为背景，展示数据的波动性
plt.plot(step_history, queue_history, 
         color='lightblue', alpha=0.3, label="Raw Data (Instant)")

# 3. 绘制平滑数据 (Smoothed Data)
# 使用深色和较粗的线条，展示趋势
plt.plot(step_history, queue_smooth, 
         color='blue', linewidth=2, linestyle='-', label=f"Moving Avg (Window={window_size})")

plt.xlabel("Simulation Step")
plt.ylabel("Total Queue Length")
plt.title(f"RL Training (DQN): Queue Length (Smoothed window={window_size})")
plt.legend()
plt.grid(True)
plt.show()
