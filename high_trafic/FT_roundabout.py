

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

# Step 4: Define Sumo configuration
step_length = 1.0

Sumo_config = [
    'sumo-gui',                          # or 'sumo'
    '-c', 'roundabout.sumocfg',
    '--net-file', 'roundabout.net.xml',
    '--route-files', 'roundabout.rou.xml',
    '--additional-files', 'roundabout.add.xml',
    '--output-prefix', 'output_',

    '--fcd-output', 'output_FCD/FCD.xml',
    '--fcd-output.signals', 'true',
    '--fcd-output.distance', 'true',
    '--fcd-output.acceleration', 'true',
    '--fcd-output.geo', 'false',
    '--scale','1.2',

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

# -------------------------
# Step 6: Define Variables
# -------------------------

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

ALPHA = 0.1            # Learning rate (α) between[0, 1]
GAMMA = 0.9            # Discount factor (γ) between[0, 1]
EPSILON = 0.1          # Exploration rate (ε) between[0, 1]

ACTIONS = list(range(16))

# Q-table dictionary: key = state tuple, value = numpy array of Q-values for each action
Q_table = {}

MIN_GREEN_STEPS = 100
last_switch_step = -MIN_GREEN_STEPS

# -------------------------
# Step 7: Define Functions
# -------------------------


def get_max_Q_value_of_state(s):
    """
    Objective Function:
    在 Q-table 中返回状态 s 的最大 Q 值，如果是新状态则初始化为 0。
    """
    if s not in Q_table:
        Q_table[s] = np.zeros(len(ACTIONS))
    return np.max(Q_table[s])


def get_reward(state):

    queues = state[:28]
    total_queue = sum(queues)
    max_queue = max(queues)  

    alpha = 1  #
    beta = 5   #
    gamma = 30 #

    # Jain's fairness index
    fairness_index = (np.sum(queues) ** 2) / (len(queues) * np.sum(np.square(queues)))
    if total_queue == 0:

        fairness_index = 1

    reward = - (alpha * total_queue + beta * max_queue) + gamma * fairness_index
    return reward


def get_queue_length(detector_id):

    # return traci.lanearea.getLastStepVehicleNumber(detector_id)
    return traci.lanearea.getJamLengthMeters(detector_id)


def get_state():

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

    if old_state not in Q_table:
        Q_table[old_state] = np.zeros(len(ACTIONS))

    old_q = Q_table[old_state][action]
    best_future_q = get_max_Q_value_of_state(new_state)
    Q_table[old_state][action] = old_q + ALPHA * (reward + GAMMA * best_future_q - old_q)


def get_action_from_policy(state):
 
    if random.random() < EPSILON:
        return random.choice(ACTIONS)
    else:
        if state not in Q_table:
            Q_table[state] = np.zeros(len(ACTIONS))
        return int(np.argmax(Q_table[state]))


def get_current_phase(tls_id):

    return traci.trafficlight.getPhase(tls_id)


# -------------------------
# Step 8: Fully Online Continuous Learning Loop
# -------------------------

# Lists to record data for plotting
step_history = []
reward_history = []
queue_history = []

cumulative_reward = 0.0
current_simulation_step = 0

print("\n=== Starting Fully Online Continuous Learning (Q-table) for Roundabout ===")

for step in range(TOTAL_STEPS):
    current_simulation_step = step

    state = get_state()

    traci.simulationStep()

    new_state = get_state()
    reward = get_reward(new_state)
    cumulative_reward += reward


    if step % 10 == 0:
        # print(f"Step {step}, "
        #       f"Action: {action}, "
        #       f"Reward: {reward:.2f}, "
        #       f"Cumulative Reward: {cumulative_reward:.2f}, "
        #       f"Queue(sum detectors): {sum(new_state[:28])}, "
        #       f"Q-values(current_state): {updated_q_vals}")

        step_history.append(step)
        reward_history.append(cumulative_reward)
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
plt.title(f"RL Training (FT roundabout): Queue Length (Smoothed window={window_size})")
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