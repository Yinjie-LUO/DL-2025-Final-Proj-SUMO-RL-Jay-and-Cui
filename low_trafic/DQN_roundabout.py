# Step 1: Add modules to provide access to specific libraries and functions
import os  # Module provides functions to handle file paths, directories, environment variables
import sys  # Module provides access to Python-specific system parameters and functions
import random
import numpy as np
import matplotlib.pyplot as plt  # Visualization
import pandas as pd
from collections import deque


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
step_length = 1.0

Sumo_config = [
    'sumo-gui',                          # or 'sumo'
    '-c', 'roundabout.sumocfg',
    '--net-file', 'roundabout.net.xml',
    '--route-files', 'roundabout.rou.xml',
    '--additional-files', 'roundabout.add.xml',
    '--output-prefix', 'output_',  # 
     '--fcd-output', 'output_FCD/FCD.xml',
    '--fcd-output.signals', 'true',
    '--fcd-output.distance', 'true',
    '--fcd-output.acceleration', 'true',
    '--fcd-output.geo', 'false',
    '--scale','0.8',

    '--step-length', str(step_length),   # 1.0 sec / timestep
    '--delay', '0',                      # no GUI delay (faster training)
    '--lateral-resolution', '0',
    '--seed', '42',                      # fixed random seed
    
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
# ==== RL State Variables (Initialize all detectors & phases to 0) ====

# Approach detectors (4 directions × 3 detectors)
EB_0 = EB_1 = EB_2 = 0
WB_0 = WB_1 = WB_2 = 0
SB_0 = SB_1 = SB_2 = 0
NB_0 = NB_1 = NB_2 = 0

# Roundabout detectors (4 segments × 4 detectors)
NW_0 = NW_1 = NW_2 = NW_3 = 0
WS_0 = WS_1 = WS_2 = WS_3 = 0
SE_0 = SE_1 = SE_2 = SE_3 = 0
EN_0 = EN_1 = EN_2 = EN_3 = 0

# Traffic light phases (4 signals)
phase_J3 = phase_J2 = phase_J1 = phase_J0 = 0


# ---- Reinforcement Learning Hyperparameters ----
TOTAL_STEPS = 20000    # The total number of simulation steps for continuous (online) training.

ALPHA = 0.1            # Learning rate (α) between[0, 1]    #If α = 1, you fully replace the old Q-value with the newly computed estimate.
                                                            #If α = 0, you ignore the new estimate and never update the Q-value.
GAMMA = 0.9            # Discount factor (γ) between[0, 1]  #If γ = 0, the agent only cares about the reward at the current step (no future rewards).
                                                            #If γ = 1, the agent cares equally about current and future rewards, looking at long-term gains.
EPSILON = 0.1          # Exploration rate (ε) between[0, 1] #If ε = 0 means very greedy, if=1 means very random

ACTIONS = list(range(16))      # The discrete action space (0 = keep phase, 1 = switch phase)




# ---- Additional Stability Parameters ----
MIN_GREEN_STEPS = 15/step_length
last_switch_step = -MIN_GREEN_STEPS

# -------------------------
# Step 7: Define Functions
# -------------------------

# def build_model(state_size, action_size):
#     """
#     Build a simple feedforward neural network that approximates Q-values.
#     """
#     model = keras.Sequential()                                 # Feedforward neural network
#     model.add(layers.Input(shape=(state_size,)))               # Input layer
#     model.add(layers.Dense(24, activation='relu'))             # First hidden layer
#     model.add(layers.Dense(24, activation='relu'))             # Second hidden layer
#     model.add(layers.Dense(action_size, activation='linear'))  # Output layer
#     model.compile(
#         loss='mse',
#         optimizer=keras.optimizers.Adam(learning_rate=0.001)
#     )
#     return model

# A deeper network
def build_model(state_size, action_size):
    """
    Build a simple feedforward neural network that approximates Q-values.
    """
    model = keras.Sequential()                                 # Feedforward neural network
    model.add(layers.Input(shape=(state_size,)))               # Input layer
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(action_size, activation='linear'))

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
state_size = 32   # (q_EB_0, q_EB_1, q_EB_2, q_SB_0, q_SB_1, q_SB_2, current_phase)
action_size = len(ACTIONS)

# Create main DQN model
dqn_model = build_model(state_size, action_size)

# Create target DQN (initially same weights)
target_model = build_model(state_size, action_size)
target_model.set_weights(dqn_model.get_weights())

TAU = 0.005     # Soft update factor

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
    queues = state[:28]
    total_queue = sum(queues)
    max_queue = max(queues) #

    
    alpha = 1  #
    beta = 5   # 
    gamma = 30 # 
    fairness_index = (np.sum(queues)**2) / (len(queues) * np.sum(np.square(queues)))
    if total_queue == 0:
        fairness_index = 1
    reward = - (alpha * total_queue + beta * max_queue)+ gamma * fairness_index
    return reward

# def get_reward(state):
#     """
#     Method 2: Negative Sum of Squared Queues
#     Penalizes long queues more heavily, promoting fairness and preventing spillover.
#     """
#     queues = state[:-1]
    
#     sum_squared = sum([q**2 for q in queues])
    
#     reward = -float(sum_squared)
    
#     return reward

def get_state():  #3.& 4. Constraint 3 & 4
    global EB_0, EB_1, EB_2, WB_0, WB_1, WB_2, SB_0, SB_1, SB_2, NB_0, NB_1, NB_2
    global NW_0, NW_1, NW_2, NW_3, WS_0, WS_1, WS_2, WS_3
    global SE_0, SE_1, SE_2, SE_3, EN_0, EN_1, EN_2, EN_3
    global phase_J3, phase_J2, phase_J1, phase_J0

    # ==== Approach lane detectors (3 per direction) ====
    EB_0 = get_queue_length("EB_0")
    EB_1 = get_queue_length("EB_1")
    EB_2 = get_queue_length("EB_2")

    WB_0 = get_queue_length("WB_0")
    WB_1 = get_queue_length("WB_1")
    WB_2 = get_queue_length("WB_2")

    SB_0 = get_queue_length("SB_0")
    SB_1 = get_queue_length("SB_1")
    SB_2 = get_queue_length("SB_2")

    NB_0 = get_queue_length("NB_0")
    NB_1 = get_queue_length("NB_1")
    NB_2 = get_queue_length("NB_2")

    # ==== Roundabout detectors (4 per segment) ====
    NW_0 = get_queue_length("NW_0")
    NW_1 = get_queue_length("NW_1")
    NW_2 = get_queue_length("NW_2")
    NW_3 = get_queue_length("NW_3")

    WS_0 = get_queue_length("WS_0")
    WS_1 = get_queue_length("WS_1")
    WS_2 = get_queue_length("WS_2")
    WS_3 = get_queue_length("WS_3")

    SE_0 = get_queue_length("SE_0")
    SE_1 = get_queue_length("SE_1")
    SE_2 = get_queue_length("SE_2")
    SE_3 = get_queue_length("SE_3")

    EN_0 = get_queue_length("EN_0")
    EN_1 = get_queue_length("EN_1")
    EN_2 = get_queue_length("EN_2")
    EN_3 = get_queue_length("EN_3")


    # ==== Traffic light phases ====
    phase_J3 = traci.trafficlight.getPhase("J3")
    phase_J2 = traci.trafficlight.getPhase("J2")
    phase_J1 = traci.trafficlight.getPhase("J1")
    phase_J0 = traci.trafficlight.getPhase("J0")

    return (
        EB_0, EB_1, EB_2, WB_0, WB_1, WB_2, SB_0, SB_1, SB_2, NB_0, NB_1, NB_2,
        NW_0, NW_1, NW_2, NW_3, WS_0, WS_1, WS_2, WS_3,
        SE_0, SE_1, SE_2, SE_3, EN_0, EN_1, EN_2, EN_3,
        phase_J3, phase_J2, phase_J1, phase_J0
    )


def apply_action(action):
    """
    Executes the chosen action on the 4 traffic lights of the roundabout.
    No green-time constraints. No yellow time. 
    If the bit = 1, switch phase. If bit = 0, keep phase.
    """

    # Decode action (0~15) → binary 4 bits
    action_bin = np.array(list(np.binary_repr(action, width=4)), dtype=int)

    # Traffic light IDs (fixed 4 signals of the roundabout)
    tls_ids = ["J3", "J2", "J1", "J0"]

    actual_action_bin = np.zeros(4, dtype=int)
    new_phases = np.zeros(4, dtype=int)

    for idx, tls_id in enumerate(tls_ids):

        # Current phase of this TL
        current_phase = traci.trafficlight.getPhase(tls_id)
        logic = traci.trafficlight.getCompleteRedYellowGreenDefinition(tls_id)[0]
        num_phases = len(logic.phases)
        next_phase = (current_phase + 1) % num_phases

        # Planned action: 0 = keep, 1 = switch
        plan = action_bin[idx]

        # ==== Simple direct behavior (no constraints) ====
        if plan == 0:
            # keep current phase
            new_phases[idx] = current_phase
            actual_action_bin[idx] = 0
        else:
            # switch phase immediately
            traci.trafficlight.setPhase(tls_id, next_phase)
            new_phases[idx] = next_phase
            actual_action_bin[idx] = 1

    # Convert actual actions back to integer 0~15
    actual_action = (
        actual_action_bin[0] * 8 +
        actual_action_bin[1] * 4 +
        actual_action_bin[2] * 2 +
        actual_action_bin[3] * 1
    )

    has_applied = 1  # always applied since no constraints

    return actual_action, has_applied, new_phases







def update_Q_table(old_state, action, reward, new_state):
    # Store experience in replay buffer
    replay_buffer.append((old_state, action, reward, new_state))

    # Do nothing if not enough samples
    if len(replay_buffer) < BATCH_SIZE:
        return

    # Sample mini-batch
    batch = random.sample(replay_buffer, BATCH_SIZE)

    states  = np.array([b[0] for b in batch], dtype=np.float32)
    actions = np.array([b[1] for b in batch], dtype=np.int32)
    rewards = np.array([b[2] for b in batch], dtype=np.float32)
    next_states = np.array([b[3] for b in batch], dtype=np.float32)

    # Predict Q(s) from online model
    q_online = dqn_model.predict(states, verbose=0)

    # Predict Q(s_next) from target model (important!)
    q_target_next = target_model.predict(next_states, verbose=0)

    # Compute TD target for each sample
    for i in range(BATCH_SIZE):
        best_next_q = np.max(q_target_next[i])
        q_online[i][actions[i]] = rewards[i] + GAMMA * best_next_q

    # Train online network
    dqn_model.fit(states, q_online, verbose=0)

    # Soft update target network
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

cumulative_reward = 0.0      
interval_reward = 0.0      

print("\n=== Starting Fully Online Continuous Learning (DQN) with Delay Handling ===")

state = get_state()
action = get_action_from_policy(state)
apply_action(action) 
ACTION_INTERVAL = 15/step_length

for step in range(TOTAL_STEPS):
    current_simulation_step = step 

    traci.simulationStep()
    

    current_instant_state = get_state()
    r = get_reward(current_instant_state)
    interval_reward += r
    cumulative_reward += r

    if step % ACTION_INTERVAL == 0 and step > 0: # This implicitly states that the green light (and the red light) exits at least for this interval
        new_state = get_state()
        
        final_reward = interval_reward 
        
        update_Q_table(state, action, final_reward, new_state)

        updated_q_vals = dqn_model.predict(to_array(state), verbose=0)[0]
        print(f"Step {step}, Action: {action}, Reward(Sum): {final_reward:.2f}, Queue: {sum(new_state[:28])}, Q-Vals: {updated_q_vals}")
        
        step_history.append(step)
        reward_history.append(cumulative_reward)
        # queue_history.append(sum(new_state[:28]))  # detector only
        queue_history.append(
            EB_0 + EB_1 + EB_2 +
            WB_0 + WB_1 + WB_2 +
            SB_0 + SB_1 + SB_2 +
            NB_0 + NB_1 + NB_2 +
            NW_0 + NW_1 + NW_2 + NW_3 +
            WS_0 + WS_1 + WS_2 + WS_3 +
            SE_0 + SE_1 + SE_2 + SE_3 +
            EN_0 + EN_1 + EN_2 + EN_3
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



# Plot Cumulative Reward over Simulation Steps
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
plt.title(f"RL Training (DQN roundabout): Queue Length (Smoothed window={window_size})")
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