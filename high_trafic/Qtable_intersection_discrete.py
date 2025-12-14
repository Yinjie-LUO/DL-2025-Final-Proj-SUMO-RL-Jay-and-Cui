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
    '--output-prefix', 'output_',  #
    
    '--begin', '0',                     # second when start data collection
    '--end', '600',                     # second when end data collection
    
    '--fcd-output', 'output_FCD/FCD.xml',
    '--fcd-output.signals', 'true',
    '--fcd-output.distance', 'true',
    '--fcd-output.acceleration', 'true',
    '--fcd-output.geo', 'false',
    '--scale', '1.2',
    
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
q_WB_0 = q_WB_1 = q_WB_2 = 0
q_SB_0 = q_SB_1 = q_SB_2 = 0
q_NB_0 = q_NB_1 = q_NB_2 = 0
current_phase = 0

lanearea_dets = traci.lanearea.getIDList()
DETECTOR_SUM_LEN = 3 * traci.lanearea.getLength(lanearea_dets[0])
STATE_UP_LIMIT = 10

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
MIN_GREEN_STEPS = 0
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
    # variance_queue = np.var(queues)  #
    
    alpha = 1  # 
    beta = 7   # 
    gamma = 30 # 
    fairness_index = (np.sum(queues)**2) / (len(queues) * np.sum(np.square(queues)))
    
    reward = - (alpha * total_queue + beta * max_queue)+ gamma * fairness_index
    return reward


def get_state():  #3.& 4. Constraint 3 & 4
    global q_EB_0, q_EB_1, q_EB_2, q_WB_0, q_WB_1, q_WB_2, q_SB_0, q_SB_1, q_SB_2, q_NB_0, q_NB_1, q_NB_2, current_phase
    global DETECTOR_SUM_LEN, STATE_UP_LIMIT  # 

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
    

    q_EB = q_EB_0 + q_EB_1 + q_EB_2
    q_WB = q_WB_0 + q_WB_1 + q_WB_2
    q_SB = q_SB_0 + q_SB_1 + q_SB_2
    q_NB = q_NB_0 + q_NB_1 + q_NB_2


    queue_lens = np.array([q_EB, q_WB, q_SB, q_NB], dtype=float)
    queue_lens[queue_lens > DETECTOR_SUM_LEN] = DETECTOR_SUM_LEN


    norm_queue_lens = np.rint(STATE_UP_LIMIT * (queue_lens / DETECTOR_SUM_LEN)).astype(int)
    # ================================================================

    # Traffic light ID
    traffic_light_id = "Node5"
    
    # Get current phase index
    current_phase = get_current_phase(traffic_light_id)
    

    return (
        int(norm_queue_lens[0]),   # Eastbound
        int(norm_queue_lens[2]),   # Southbound
        int(current_phase)
    )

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




# def get_queue_length(detector_id): #8.Constraint 8
#     return traci.lanearea.getLastStepVehicleNumber(detector_id)
def get_queue_length(detector_id): #8.Constraint 8
    return traci.lanearea.getJamLengthMeters(detector_id)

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

cumulative_reward = 0.0      #
interval_reward = 0.0        # 

print("\n=== Starting Fully Online Continuous Learning (DQN) with Delay Handling ===")

# 
state = get_state()
action = get_action_from_policy(state)
apply_action(action) # 
ACTION_INTERVAL = 10/step_length # 10s waiting the action to take effect

print("\n=== Starting Fully Online Continuous Learning ===")
for step in range(TOTAL_STEPS):

  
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

# Print final Q-table info
print("\nOnline Training completed. Final Q-table size:", len(Q_table))
for st, actions in Q_table.items():
    print("State:", st, "-> Q-values:", actions)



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
plt.title(f"RL Training (Qtable intersection): Queue Length (Smoothed window={window_size})")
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