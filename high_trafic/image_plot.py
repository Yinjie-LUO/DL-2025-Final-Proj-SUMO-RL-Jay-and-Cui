import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 16,        
    "axes.titlesize": 16,   
    "axes.labelsize": 16,   
    "xtick.labelsize": 14,  
    "ytick.labelsize": 14,  
    "legend.fontsize": 14,  
    "legend.title_fontsize": 16, 
})

data_dir = "results_data"          
window_size = 50                  

def load_and_smooth(npz_path, window_size):
    data = np.load(npz_path)

    # step_history / step， queue_history / queue
    if "step_history" in data.files:
        step_history = data["step_history"]
    else:
        step_history = data["step"]

    if "queue_history" in data.files:
        queue_history = data["queue_history"]
    else:
        queue_history = data["queue"]

    # 
    kernel = np.ones(window_size) / window_size
    queue_smooth = np.convolve(queue_history, kernel, mode="valid")
    step_smooth = step_history[window_size-1:]

    return step_history, queue_history, step_smooth, queue_smooth

# ========= Roundabout =========
roundabout_files = [
    ("DQN",      "DQN_roundabout_queue_data.npz",             "tab:blue",   "-"),
    ("FixedTime","FT_roundabout_queue_data.npz",              "tab:orange", "--"),
    ("Q-table",  "Qtable_roundabout_discrete_queue_data.npz", "tab:green",  "-."),
]

plt.figure(figsize=(10, 6))

for label, filename, color, linestyle in roundabout_files:
    path = os.path.join(data_dir, filename)
    step_history, queue_history, step_smooth, queue_smooth = load_and_smooth(path, window_size)


    plt.plot(step_history, queue_history,
             color=color, alpha=0.15, linewidth=1)


    plt.plot(step_smooth, queue_smooth,
             color=color, linestyle=linestyle, linewidth=2,
             label=label)

plt.xlabel("Simulation Step")
plt.ylabel("Total Queue Length")
plt.title(f"Roundabout: Queue Length Comparison (Smoothed, window={window_size})")
plt.legend(title="Method")
plt.grid(True)
plt.tight_layout()


intersection_files = [
    ("DQN",      "DQN_intersection_queue_data.npz",             "tab:blue",   "-"),
    ("FixedTime","FT_intersection_queue_data.npz",              "tab:orange", "--"),
    ("Q-table",  "Qtable_intersection_discrete_queue_data.npz", "tab:green",  "-."),
]

plt.figure(figsize=(10, 6))

for label, filename, color, linestyle in intersection_files:
    path = os.path.join(data_dir, filename)
    step_history, queue_history, step_smooth, queue_smooth = load_and_smooth(path, window_size)


    plt.plot(step_history, queue_history,
             color=color, alpha=0.15, linewidth=1)


    plt.plot(step_smooth, queue_smooth,
             color=color, linestyle=linestyle, linewidth=2,
             label=label)

plt.xlabel("Simulation Step")
plt.ylabel("Total Queue Length")
plt.title(f"Intersection: Queue Length Comparison (Smoothed, window={window_size})")
plt.legend(title="Method")
plt.grid(True)
plt.tight_layout()

plt.show()
