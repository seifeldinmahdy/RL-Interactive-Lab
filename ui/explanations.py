ALGORITHM_EXPLANATIONS = {
    "Policy Iteration": """

**Policy Iteration** is a dynamic programming method that finds the optimal policy through two alternating steps:

1. **Policy Evaluation**: Calculate the value function V(s) for the current policy by solving the Bellman equation iteratively until convergence.

2. **Policy Improvement**: Update the policy by choosing actions that maximize expected value based on the calculated value function.

**Key Characteristics:**
- Guaranteed to converge to the optimal policy
- Works well for small, discrete state spaces
- Requires complete knowledge of the environment (model-based)
- Computationally expensive for large state spaces

**When to use:** Ideal for GridWorld, FrozenLake, and other tabular environments where the transition dynamics are known.
""",

    "Value Iteration": """

**Value Iteration** combines policy evaluation and improvement into a single update step, directly computing the optimal value function.

**Algorithm:**
```
For each state s:
    V(s) = max_a [ R(s,a) + γ * Σ P(s'|s,a) * V(s') ]
```

**Key Characteristics:**
- Often faster than Policy Iteration per sweep
- Simpler to implement
- Requires complete environment model
- May need more iterations to converge

**Convergence:** The algorithm stops when the maximum change in value function falls below threshold θ (theta).
""",

    "Monte Carlo First-visit": """

**First-Visit Monte Carlo** learns state values by averaging returns observed only on the first visit to each state within an episode.

**How it works:**
1. Generate a complete episode following the current policy
2. For each state, record the return (cumulative discounted reward) from the **first** time it's visited
3. Average these returns across episodes to estimate V(s)

**Key Characteristics:**
- Unbiased estimator of the true value function
- Simpler bookkeeping than every-visit
- May be slower to converge than every-visit for some problems
- Only works for episodic tasks
""",

    "Monte Carlo Every-visit": """

**Every-Visit Monte Carlo** learns state values by averaging returns from every visit to each state within an episode.

**How it works:**
1. Generate a complete episode following the current policy
2. For each state, record the return from **every** time it's visited
3. Average all returns across all visits and episodes

**Key Characteristics:**
- Often converges faster in practice
- Makes better use of available data
- Slightly biased (but consistent) estimator
- Only works for episodic tasks
""",

    "Monte Carlo With Exploring Starts": """

**Exploring Starts MC** ensures exploration by randomly selecting the initial state-action pair for each episode.

**How it works:**
1. Start each episode with a random state AND random action
2. Follow the greedy policy thereafter
3. Update Q-values based on observed returns

**Key Characteristics:**
- Guarantees all state-action pairs are visited
- Can learn optimal policy without ε-greedy
- Requires ability to start from any state-action pair
- Not practical for many real-world problems

**Use case:** Best for environments where you can control the starting conditions (like simulations).
""",

    "Epsilon-greedy Monte Carlo": """

**ε-Greedy Monte Carlo** maintains exploration throughout training by using an ε-greedy policy instead of exploring starts.

**How it works:**
1. Follow ε-greedy policy: with probability ε take random action, otherwise take greedy action
2. Generate complete episodes
3. Update Q-values based on observed returns

**Key Characteristics:**
- Practical for real-world problems
- No need for exploring starts assumption
- Balances exploration and exploitation
- May converge to suboptimal policy if ε not decayed

**Tip:** Usually ε is decayed over time from higher values (0.3-1.0) to lower values (0.01-0.1).
""",

    "TD(0)": """

**TD(0)** learns value functions by bootstrapping - updating estimates based on other estimates after each step.

**TD(0) Update Rule:**
```
V(s) ← V(s) + α * [R + γ * V(s') - V(s)]
```

Where `R + γ * V(s') - V(s)` is the **TD Error** (δ).

**Key Characteristics:**
- Can learn from incomplete episodes
- Lower variance than Monte Carlo
- Updates after each step (online learning)
- Biased estimates (due to bootstrapping)

**TD is the foundation for:** SARSA, Q-Learning, and modern Deep RL algorithms.
""",

    "n-Step TD": """

**n-Step TD** bridges the gap between one-step TD and Monte Carlo by using n steps of actual rewards before bootstrapping.

**n-Step Return:**
```
G(t:t+n) = R(t+1) + γR(t+2) + ... + γ^(n-1)R(t+n) + γ^n V(S(t+n))
```

**Special Cases:**
- **n=1**: Standard TD(0)
- **n=∞**: Monte Carlo

**Key Characteristics:**
- Flexible bias-variance tradeoff
- Often faster learning than TD(0)
- Requires storing n steps of experience
- Delayed updates

**Tuning n:** Smaller n = more bias, lower variance. Larger n = less bias, higher variance.
""",

    "SARSA": """

**SARSA** is an **on-policy** TD control algorithm that learns Q-values by following and improving the same policy.

**Update Rule:**
```
Q(s,a) ← Q(s,a) + α * [R + γ * Q(s',a') - Q(s,a)]
```

The name comes from the tuple: **(S, A, R, S', A')**

**Key Characteristics:**
- On-policy: Learns the value of the policy being followed
- Safer exploration (respects ε-greedy during learning)
- Good for risky environments (like Cliff Walking)
- May learn suboptimal policies if exploration is high

**vs Q-Learning:** SARSA considers actual next actions (including exploratory ones), making it more conservative but safer.
""",

    "Q-Learning": """

**Q-Learning** is an **off-policy** TD control algorithm that learns the optimal Q-function regardless of the policy being followed.

**Update Rule:**
```
Q(s,a) ← Q(s,a) + α * [R + γ * max_a' Q(s',a') - Q(s,a)]
```

**Key Characteristics:**
- Off-policy: Can learn from any behavioral policy
- Directly learns optimal policy
- Can use experience replay
- May overestimate values (maximization bias)
- Can be unstable with function approximation

**Foundation for:** Deep Q-Networks (DQN), Double DQN, and many modern algorithms.

**Exploration:** Typically uses ε-greedy, but the learning target always uses the greedy action.
"""
}


HYPERPARAMETER_TOOLTIPS = {
    "gamma": """
**γ (Gamma) - Discount Factor**

Controls how much the agent values future rewards vs immediate rewards.

- **Range:** 0.0 to 1.0
- **γ = 0:** Agent only cares about immediate reward (myopic)
- **γ = 1:** Agent values all future rewards equally (far-sighted)
- **Typical values:** 0.9 to 0.99

*Higher γ → Agent plans further ahead*
""",

    "alpha": """
**α (Alpha) - Learning Rate**

Controls how quickly the agent updates its value estimates.

- **Range:** 0.0 to 1.0
- **α = 0:** No learning (values never change)
- **α = 1:** Completely replace old estimate with new
- **Typical values:** 0.01 to 0.5

*Higher α → Faster learning but more oscillation*
""",

    "epsilon": """
**ε (Epsilon) - Exploration Rate**

Controls the exploration-exploitation tradeoff in ε-greedy policies.

- **Range:** 0.0 to 1.0
- **ε = 0:** Pure exploitation (always greedy)
- **ε = 1:** Pure exploration (always random)
- **Typical values:** 0.1 to 0.3 (often decayed over time)

*Higher ε → More exploration of new actions*
""",

    "theta": """
**θ (Theta) - Convergence Threshold**

Stopping criterion for iterative algorithms like Policy/Value Iteration.

- **Range:** Very small positive values
- **Typical values:** 1e-6 to 1e-4

The algorithm stops when the maximum change in value function
falls below this threshold.

*Smaller θ → More precise but longer computation*
""",

    "episodes": """
**Number of Episodes**

Total episodes to run during training.

- **Episode:** One complete sequence from start to terminal state
- **Typical values:** 100 to 10,000

*More episodes → Better learning but longer training*
""",

    "max_steps": """
**Maximum Steps per Episode**

Limits steps in each episode to prevent infinite loops.

- **Typical values:** 100 to 1,000

*Prevents the agent from getting stuck forever*
""",

    "n_steps": """
**n (Number of Steps) - for n-step TD**

Number of steps to look ahead before bootstrapping.

- **n = 1:** Standard TD(0)
- **n = ∞:** Monte Carlo
- **Typical values:** 2 to 10

*Larger n → More accurate but higher variance*
"""
}


ENVIRONMENT_DESCRIPTIONS = {
    "Portal Grid": """
**Portal Grid** - A magical grid environment with teleportation portals.
Navigate from start to goal, but watch for the portals!
Stepping on the Blue Portal (IN) teleports you to the Orange Portal (OUT).
Actions: Up, Down, Left, Right.
""",

    "Escape the Phantom": """
**Escape the Phantom** - A spooky survival game where you must escape the phantom.
The Survivor (green) must reach the Exit (gold star) before being caught.
The Phantom (red ghost) chases you - avoid it at all costs!
If caught, the episode ends with a penalty.
""",

    "Cliff Walking": """
**Cliff Walking** - Navigate along a cliff edge to reach the goal.
Falling off the cliff gives a large negative reward.
Classic environment for comparing SARSA vs Q-Learning.
""",

    "Racetrack": """
**Racetrack** - Control a race car on a track.
Actions control velocity changes. Must stay on track and reach the finish line.
A more complex environment with velocity state.
""",

    "Taxi": """
**Taxi** - Pick up and drop off passengers at designated locations.
Navigate a grid, pick up a passenger, and deliver them to their destination.
Rewards for successful delivery, penalties for illegal actions.
""",

    "Catcher": """
**Catcher** - Catch falling objects with a paddle.
Move left or right to catch fruits before they hit the ground.
An arcade-style game for testing RL agents.
"""
}
