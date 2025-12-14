# Step 1: Add modules to provide access to specific libraries and functions
import os  # Module provides functions to handle file paths, directories, environment variables
import sys  # Module provides access to Python-specific system parameters and functions
import random
import numpy as np
import matplotlib.pyplot as plt  # Visualization
import pandas as pd
from collections import deque
import inspect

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

step_length = 1.0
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
    '--scale','0.8',
    
     '--step-length', str(step_length),   # 1.0 sec / timestep
    '--delay', '0',                   # delay(ms) / time step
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

REPLAY_BUFFER_SIZE = 50000
BATCH_SIZE = 64
replay_buffer = deque(maxlen=REPLAY_BUFFER_SIZE)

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
MIN_GREEN_STEPS = 0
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

# def build_model(state_size, action_size):
#     """
#     Build a simple feedforward neural network that approximates Q-values.
#     """
#     model = keras.Sequential()                                 # Feedforward neural network
#     model.add(layers.Input(shape=(state_size,)))               # Input layer
#     model.add(layers.Dense(128, activation='relu'))
#     model.add(layers.Dense(128, activation='relu'))
#     model.add(layers.Dense(64, activation='relu'))
#     model.add(layers.Dense(action_size, activation='linear'))

#     model.compile(
#         loss='mse',
#         optimizer=keras.optimizers.Adam(learning_rate=0.001)
#     )
#     return model

def to_array(state_tuple):
    """
    Convert the state tuple into a NumPy array for neural network input.
    """
    return np.array(state_tuple, dtype=np.float32).reshape((1, -1))

    # Create the DQN model
state_size = 7   # (q_EB_0, q_EB_1, q_EB_2, q_SB_0, q_SB_1, q_SB_2, current_phase)
action_size = len(ACTIONS)

dqn_model = build_model(state_size, action_size)
target_model = build_model(state_size, action_size)
target_model.set_weights(dqn_model.get_weights())
TAU = 1

def soft_update(target_model, source_model):
    """
    Soft update: θ_target = τ * θ_online + (1-τ) * θ_target
    """
    target_weights = target_model.get_weights()
    source_weights = source_model.get_weights()

    new_weights = []
    for tw, sw in zip(target_weights, source_weights):
        new_weights.append(tw * (1 - TAU) + sw * TAU)

    target_model.set_weights(new_weights)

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



def get_reward(state):
    queues = state[:-1]
    total_queue = sum(queues)
    max_queue = max(queues)
    
    alpha = 1 
    beta = 7  
    gamma = 30 
    fairness_index = (np.sum(queues)**2) / (len(queues) * np.sum(np.square(queues)))
    if total_queue == 0:
        fairness_index = 1

    reward = - (alpha * total_queue + beta * max_queue)+ gamma * fairness_index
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




def update_Q_table(old_state, action, reward, new_state):
    replay_buffer.append((old_state, action, reward, new_state))

    if len(replay_buffer) < BATCH_SIZE:
        return

    batch = random.sample(replay_buffer, BATCH_SIZE)

    states      = np.array([b[0] for b in batch], dtype=np.float32)
    actions     = np.array([b[1] for b in batch], dtype=np.int32)
    rewards     = np.array([b[2] for b in batch], dtype=np.float32)
    next_states = np.array([b[3] for b in batch], dtype=np.float32)

    q_online = dqn_model.predict(states, verbose=0)
    q_target_next = target_model.predict(next_states, verbose=0)

    for i in range(BATCH_SIZE):
        best_next_q = np.max(q_target_next[i])
        q_online[i][actions[i]] = rewards[i] + GAMMA * best_next_q

    dqn_model.fit(states, q_online, verbose=0)

    soft_update(target_model, dqn_model)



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

# def get_queue_length(detector_id): #8.Constraint 8
#     return traci.lanearea.getLastStepHaltingNumber(detector_id)

def get_queue_length(detector_id): #8.Constraint 8
    return traci.lanearea.getJamLengthMeters(detector_id)

def get_current_phase(tls_id): #8.Constraint 8
    return traci.trafficlight.getPhase(tls_id)


# -------------------------
# Step 8: Fully Online Continuous Learning Loop (With Action Delay)
# -------------------------

# Lists to record data for plotting
step_history = []
reward_history = []
queue_history = []
current_simulation_step = 0

cumulative_reward = 0.0      #
interval_reward = 0.0        # 

print("\n=== Starting Fully Online Continuous Learning (DQN) with Delay Handling ===")

state = get_state()
action = get_action_from_policy(state)
apply_action(action) # 
ACTION_INTERVAL = 15/step_length # 10s waiting the action to take effect

for step in range(TOTAL_STEPS):
    current_simulation_step = step 


    traci.simulationStep()
    

    current_instant_state = get_state()
    r = get_reward(current_instant_state)
    interval_reward += r
    cumulative_reward += r

    if step % ACTION_INTERVAL == 0 and step > 0:
        new_state = get_state()
        
        final_reward = interval_reward 
        
        update_Q_table(state, action, final_reward, new_state)

        
        step_history.append(step)
        reward_history.append(cumulative_reward)
        queue_history.append(
            q_EB_0 + q_EB_1 + q_EB_2 +
            q_WB_0 + q_WB_1 + q_WB_2 +
            q_SB_0 + q_SB_1 + q_SB_2 +
            q_NB_0 + q_NB_1 + q_NB_2
        )

        state = new_state
        action = get_action_from_policy(state)
        
        apply_action(action)
        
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

window_size = 50 

queue_series = pd.Series(queue_history)
queue_smooth = queue_series.rolling(window=window_size).mean()

plt.figure(figsize=(10, 6))

plt.plot(step_history, queue_history, 
         color='lightblue', alpha=0.3, label="Raw Data (Instant)")

plt.plot(step_history, queue_smooth, 
         color='blue', linewidth=2, linestyle='-', label=f"Moving Avg (Window={window_size})")

plt.xlabel("Simulation Step")
plt.ylabel("Total Queue Length")
plt.title(f"RL Training (DQN intersection): Queue Length (Smoothed window={window_size})")
plt.legend()
plt.grid(True)

import os
import numpy as np
import inspect
import matplotlib.pyplot as plt

current_file = os.path.splitext(os.path.basename(inspect.getfile(inspect.currentframe())))[0]

data_dir = "results_data"
os.makedirs(data_dir, exist_ok=True)

data_path = os.path.join(data_dir, f"{current_file}_queue_data.npz")
np.savez(
    data_path,
    step=np.array(step_history),
    queue=np.array(queue_history),
    window_size=window_size
)

print(f"[Data Saved] {data_path}")


fig_dir = "results_fig"
os.makedirs(fig_dir, exist_ok=True)

fig_path = os.path.join(fig_dir, f"{current_file}_queue_plot.png")
plt.savefig(fig_path, dpi=300, bbox_inches='tight')

print(f"[Figure Saved] {fig_path}")

plt.show()



import os
import numpy as np
import inspect


current_file = os.path.splitext(os.path.basename(inspect.getfile(inspect.currentframe())))[0]

save_dir = "results_data"
os.makedirs(save_dir, exist_ok=True)

np.savez(
    os.path.join(save_dir, f"{current_file}_queue_data.npz"),
    step=np.array(step_history),
    queue=np.array(queue_history),
    window_size=window_size
)

print(f"[Data Saved] {current_file}_queue_data.npz 已保存到 {save_dir}/")