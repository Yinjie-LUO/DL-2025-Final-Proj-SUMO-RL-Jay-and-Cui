# Reinforcement Learning–Based Traffic Signal Control with SUMO

This repository contains Python scripts for training and evaluating reinforcement learning (RL) controllers for:

- A **single signalized intersection**, and  
- A **signalized roundabout**,

using the SUMO microscopic traffic simulator and two main RL approaches:

- **Tabular Q-learning** (discrete state space)  
- **Deep Q-Networks (DQN)** with neural networks

Traffic demand is controlled via SUMO’s `--scale` parameter in each script’s `Sumo_config`. 

## SUMO Installation and Environment Setup

All scripts assume a working SUMO installation and use SUMO’s Python interface **TraCI**.



**This work was completed by:**

- **Yinjie Luo** (`yl11109`)
- **Xiangyu Cui** (`xc3212`)