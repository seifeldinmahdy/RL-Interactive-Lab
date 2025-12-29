# RL Interactive Lab - Project Report

## Overview

The **RL Interactive Lab** is an educational tool designed to help users learn and experiment with Reinforcement Learning algorithms. Built with Streamlit and Pygame, it provides an interactive environment for training RL agents across various environments with real-time visualization and comprehensive parameter controls.

---

## Algorithms Implemented

The project implements **10 reinforcement learning algorithms** across three major categories:

### Dynamic Programming (Model-Based)

| Algorithm | Description |
|-----------|-------------|
| **Policy Iteration** | Iteratively evaluates and improves policies until convergence |
| **Value Iteration** | Computes optimal value function directly, deriving policy at the end |

### Monte Carlo Methods (Model-Free, Episodic)

| Algorithm | Description |
|-----------|-------------|
| **Monte Carlo First-Visit** | Updates values using returns from first visit to each state |
| **Monte Carlo Every-Visit** | Updates values using returns from every visit to each state |
| **Monte Carlo With Exploring Starts** | Ensures exploration via random starting state-action pairs |
| **Epsilon-greedy Monte Carlo** | Uses epsilon-greedy policy for exploration during learning |

### Temporal Difference Methods (Model-Free, Online)

| Algorithm | Description |
|-----------|-------------|
| **TD(0)** | Single-step temporal difference learning for value estimation |
| **n-Step TD** | Multi-step TD learning, bridging TD(0) and Monte Carlo |
| **SARSA** | On-policy TD control using state-action-reward-state-action updates |
| **Q-Learning** | Off-policy TD control learning the optimal Q-function |

---

## Environments Implemented

The project features **6 environments** with varying complexity:

### Grid-Based Environments

| Environment | Description | State Space |
|------------|-------------|-------------|
| **Portal Grid** | Navigate a grid with teleportation portals | Discrete grid positions |
| **Escape the Phantom** | Evade a chasing phantom to reach the exit | Agent + phantom positions |
| **Cliff Walking** | Navigate along a cliff edge to reach the goal | 4x12 grid |
| **Taxi** | Pick up and drop off passengers at colored depots | 5x5 grid + passenger state |

### Continuous/Complex Environments

| Environment | Description | State Space |
|------------|-------------|-------------|
| **Racetrack** | Control a vehicle's velocity to complete a track | Position + velocity |
| **Catcher** | Move a paddle to catch falling fruit | Paddle/fruit positions |

---

## Parameter Adjustment Capabilities

### Hyperparameters

| Parameter | Range | Applicable Algorithms |
|-----------|-------|----------------------|
| **Gamma (Discount Factor)** | 0.0 - 1.0 | All algorithms |
| **Alpha (Learning Rate)** | 0.01 - 1.0 | TD and MC methods |
| **Epsilon (Exploration Rate)** | 0.0 - 1.0 | SARSA, Q-Learning, Epsilon-greedy MC |
| **Theta (Convergence)** | 10^-8 to 10^-2 | Policy/Value Iteration |
| **n (Steps)** | 1 - 20 | n-Step TD |

### Training Settings

| Setting | Range | Description |
|---------|-------|-------------|
| **Episodes** | 10 - 100,000 | Number of training episodes |
| **Max Steps** | 10 - 10,000 | Maximum steps per episode |
| **Max Iterations** | 10 - 10,000 | For DP algorithms |

### Epsilon Decay

- **Enable/Disable** epsilon decay during training
- **Minimum Epsilon** threshold (0.01 - current epsilon)
- Exponential decay factor of 0.995 per episode

---

## Visualization Techniques

### Pygame-Based Rendering

The project uses a custom **headless Pygame renderer** for high-quality, real-time visualizations:

#### Visual Features

- **Glow Effects**: Agents, goals, and interactive elements have dynamic glow effects
- **Gradient Shading**: Depth and dimensionality through gradient fills
- **Color Coding**: Consistent color schemes across environments
- **Smooth Animations**: Real-time state transitions during training

#### Environment-Specific Visualizations

| Environment | Visual Elements |
|------------|-----------------|
| **Portal Grid** | Blue/orange portal rings, glowing agent, star goal |
| **Escape the Phantom** | Animated ghost sprite, survivor glow, spooky atmosphere |
| **Cliff Walking** | Cliff texture, safe path highlighting |
| **Taxi** | Colored depot zones, passenger indicator, taxi sprite |
| **Racetrack** | Track texture, velocity arrows, trajectory trail |
| **Catcher** | Arcade aesthetic, neon effects, scoring display |

### Training Metrics Visualization

Built with **Matplotlib** for analytical charts:

| Chart Type | Data Displayed |
|------------|---------------|
| **Reward Curve** | Episode rewards over time with moving average |
| **Episode Length** | Steps per episode tracking |
| **Epsilon Decay** | Exploration rate over training |
| **Value Function Heatmap** | Learned state values as color gradient |
| **Policy Grid** | Optimal action arrows per state |
| **Combined Summary** | Multi-panel training overview |

### Real-Time UI Elements

- **Progress Bars**: Training and visualization progress
- **Live Metrics**: Episode count, total steps, current reward
- **Session Info**: Training state, Q-table statistics
- **Training Log**: Timestamped event logging

---

## Technology Stack

| Component | Technology |
|-----------|------------|
| **Frontend** | Streamlit |
| **Visualization** | Pygame, Matplotlib |
| **Backend** | Python, NumPy |

---

## Project Structure

```
rl-interactive-lab/
├── app.py                 # Main application entry
├── ui/
│   ├── sidebar.py         # Control panel and parameters
│   ├── layouts.py         # Main visualization layout
│   └── explanations.py    # Educational content
├── src/
│   ├── algorithms/        # 10 RL algorithm implementations
│   ├── environments/      # 6 environment implementations
│   └── utils/
│       ├── pygame_renderer.py   # Visualization engine
│       └── training_plots.py    # Matplotlib charts
```

---
