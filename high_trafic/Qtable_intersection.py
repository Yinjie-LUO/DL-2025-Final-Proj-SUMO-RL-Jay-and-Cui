




# Do not use this code





# Step 1: Add modules to provide access to specific libraries and functions
import os  # Module provides functions to handle file paths, directories, environment variables
import sys  # Module provides access to Python-specific system parameters and functions
import random
import numpy as np
import matplotlib.pyplot as plt  # Visualization
import pandas as pd


# Step 2: Establish path to SUMO (SUMO_HOME)
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

# Step 3: Add Traci module to provide access to specific libraries and functions
import traci  # Static network information (such as reading and analyzing network files)

step_length = 1.0
# Step 4: Define Sumo configuration
Sumo_config = [
    'sumo-gui',
    '-c', 'intersection.sumocfg',
    '--net-file', 'intersection.net.xml',
    '--route-files', 'intersection.rou.xml',
    '--additional-files', 'intersection.add.xml',
    '--output-prefix', 'output_',  # 注意加上文件夹路径和斜杠
    
    '--begin', '0',                     # second when start data collection
    '--end', '600',                     # second when end data collection
    
    '--fcd-output', 'output_FCD/FCD.xml',
    '--fcd-output.signals', 'true',
    '--fcd-output.distance', 'true',
    '--fcd-output.acceleration', 'true',
    '--fcd-output.geo', 'false',
    
    '--step-length', str(step_length),   # 1.0 sec / timestep
    '--delay', '0',                   # delay(ms) / time step
    '--lateral-resolution', '0',
    '--start',
    '--quit-on-end'
]

# Step 5: Open connection between SUMO and Traci
traci.start(Sumo_config)
traci.gui.setSchema("View #0", "real world")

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

# Q-table dictionary: key = state tuple, value = numpy array of Q-values for each action
Q_table = {}

# ---- Additional Stability Parameters ----
MIN_GREEN_STEPS = 100
last_switch_step = -MIN_GREEN_STEPS

# -------------------------
# Step 7: Define Functions
# -------------------------



def get_max_Q_value_of_state(s): #1. Objective Function 1
    if s not in Q_table:
        Q_table[s] = np.zeros(len(ACTIONS))
    return np.max(Q_table[s])

# def get_reward(state):  #2. Constraint 2 
#     """
#     Simple reward function:
#     Negative of total queue length to encourage shorter queues.
#     """
#     total_queue = sum(state[:-1])  # Exclude the current_phase element
#     reward = -float(total_queue)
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
    
    # reward = - (alpha * total_queue + beta * max_queue + gamma * fairness_index) #很奇怪，完全错误的定义跑出来竟然是对的。。。
    reward = - (alpha * total_queue + beta * max_queue)- gamma * fairness_index
    return reward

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
    if old_state not in Q_table:
        Q_table[old_state] = np.zeros(len(ACTIONS))
    
    
    # 1) Predict current Q-values from old_state (current state)
    old_q = Q_table[old_state][action]
    # 2) Predict Q-values for new_state to get max future Q (new state)
    best_future_q = get_max_Q_value_of_state(new_state)
    # 3) Incorporate ALPHA to partially update the Q-value and update Q table
    Q_table[old_state][action] = old_q + ALPHA * (reward + GAMMA * best_future_q - old_q)







def get_action_from_policy(state): #7. Constraint 7
    if random.random() < EPSILON:
        return random.choice(ACTIONS)
    else:
        if state not in Q_table:
            Q_table[state] = np.zeros(len(ACTIONS))
        return int(np.argmax(Q_table[state]))




def get_queue_length(detector_id): #8.Constraint 8
    return traci.lanearea.getLastStepVehicleNumber(detector_id)
# def get_queue_length(detector_id): #8.Constraint 8
#     return traci.lanearea.getJamLengthMeters(detector_id)

def get_current_phase(tls_id): #8.Constraint 8
    return traci.trafficlight.getPhase(tls_id)

# -------------------------
# Step 8: Fully Online Continuous Learning Loop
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
ACTION_INTERVAL = 10/step_length # 10s waiting the action to take effect

print("\n=== Starting Fully Online Continuous Learning ===")
for step in range(TOTAL_STEPS):

    # 1. 执行仿真的一步
    traci.simulationStep()
    
    # 2. 获取这一微小步的 Reward 并累加
    # 即使不决策，我们也要记录这一刻的排队惩罚
    current_instant_state = get_state()
    r = get_reward(current_instant_state)
    interval_reward += r
    cumulative_reward += r

    if step % ACTION_INTERVAL == 0 and step > 0:
        new_state = get_state()
        final_reward = interval_reward 
        # 用区间 reward 更新 Q
        update_Q_table(state, action, final_reward, new_state)

        # 记录
        step_history.append(step)
        reward_history.append(cumulative_reward)
        queue_history.append(sum(new_state[:28]))

        state = new_state
        action = get_action_from_policy(state)

        # 执行动作
        apply_action(action)

        # 重置 interval reward
        interval_reward = 0.0
     
# -------------------------
# Step 9: Close connection between SUMO and Traci
# -------------------------
traci.close()

# Print final Q-table info
print("\nOnline Training completed. Final Q-table size:", len(Q_table))
for st, actions in Q_table.items():
    print("State:", st, "-> Q-values:", actions)

# -------------------------
# Visualization of Results
# -------------------------

# Plot Cumulative Reward over Simulation Steps
# plt.figure(figsize=(10, 6))
# plt.plot(step_history, reward_history, marker='o', linestyle='-', label="Cumulative Reward")
# plt.xlabel("Simulation Step")
# plt.ylabel("Cumulative Reward")
# plt.title("RL Training: Cumulative Reward over Steps")
# plt.legend()
# plt.grid(True) 
# plt.show()


# Plot Cumulative Reward over Simulation Steps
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
plt.title(f"RL Training (Qtable roundabout): Queue Length (Smoothed window={window_size})")
plt.legend()
plt.grid(True)

import os
import numpy as np
import inspect
import matplotlib.pyplot as plt

# ------------------------------------------
# 保存数据（自动按文件名命名）
# ------------------------------------------

# 获取当前脚本文件名（不含路径与扩展名）
current_file = os.path.splitext(os.path.basename(inspect.getfile(inspect.currentframe())))[0]

data_dir = "results_data"
os.makedirs(data_dir, exist_ok=True)

# 保存原始数据
data_path = os.path.join(data_dir, f"{current_file}_queue_data.npz")
np.savez(
    data_path,
    step=np.array(step_history),
    queue=np.array(queue_history),
    window_size=window_size
)

print(f"[Data Saved] {data_path}")

# ------------------------------------------
# 保存图片（自动按文件名命名）
# ------------------------------------------

fig_dir = "results_fig"
os.makedirs(fig_dir, exist_ok=True)

# 保存图片，300 dpi 适合论文
fig_path = os.path.join(fig_dir, f"{current_file}_queue_plot.png")
plt.savefig(fig_path, dpi=300, bbox_inches='tight')

print(f"[Figure Saved] {fig_path}")

plt.show()



import os
import numpy as np
import inspect

# ------------------------------------------
# 保存数据（自动按文件名命名）
# ------------------------------------------

# 获取当前脚本文件名（不含路径与扩展名）
current_file = os.path.splitext(os.path.basename(inspect.getfile(inspect.currentframe())))[0]

save_dir = "results_data"
os.makedirs(save_dir, exist_ok=True)

# 保存原始数据
np.savez(
    os.path.join(save_dir, f"{current_file}_queue_data.npz"),
    step=np.array(step_history),
    queue=np.array(queue_history),
    window_size=window_size
)

print(f"[Data Saved] {current_file}_queue_data.npz 已保存到 {save_dir}/")