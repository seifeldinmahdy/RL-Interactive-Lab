import streamlit as st
import numpy as np
import time
from typing import Dict, Any
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ui.sidebar import render_sidebar
from ui.layouts import render_main_layout, update_canvas

from src.utils.pygame_renderer import (
    get_renderer,
    render_grid_env,
    render_racetrack,
    render_catcher,
    render_taxi,
    render_portal_grid,
    render_escape,
)

from src.environments import (
    get_environment,
    PortalGrid,
    EscapePhantom,
    CliffWalking,
    Racetrack,
    Taxi,
    Catcher,
)

from src.algorithms import (
    QLearningAgent,
    SARSAAgent,
    PolicyIterationAgent,
    ValueIterationAgent,
    TD0Agent,
    NStepTDAgent,
    MCFirstVisitAgent,
    MCEveryVisitAgent,
    MCEpsilonGreedyAgent,
    MCExploringStartsAgent,
    get_agent,
)

from src.utils.training_plots import (
    create_reward_plot,
    create_episode_length_plot,
    create_epsilon_decay_plot,
    create_value_function_heatmap,
    create_policy_grid,
    create_combined_training_summary,
)


st.set_page_config(
    page_title="RL Interactive Lab",
    page_icon="RL",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/your-repo/rl-interactive-lab',
        'Report a bug': 'https://github.com/your-repo/rl-interactive-lab/issues',
        'About': '# RL Interactive Lab\nAn educational tool for learning Reinforcement Learning algorithms.'
    }
)


st.markdown("""
<style>
    /* Main app styling */
    .main {
        padding: 1rem;
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background-color:
        border-radius: 10px;
        padding: 10px;
    }

    /* Training status indicator */
    .training-status {
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }

    .training-active {
        background-color:
        border: 1px solid
    }

    .training-stopped {
        background-color:
        border: 1px solid
    }

    /* Hide streamlit branding */
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


def initialize_session_state():

    if "training_running" not in st.session_state:
        st.session_state.training_running = False

    if "training_paused" not in st.session_state:
        st.session_state.training_paused = False

    if "episode_count" not in st.session_state:
        st.session_state.episode_count = 0

    if "total_steps" not in st.session_state:
        st.session_state.total_steps = 0

    if "rewards_history" not in st.session_state:
        st.session_state.rewards_history = []

    if "steps_history" not in st.session_state:
        st.session_state.steps_history = []

    if "epsilon_history" not in st.session_state:
        st.session_state.epsilon_history = []

    if "q_table" not in st.session_state:
        st.session_state.q_table = None

    if "value_function" not in st.session_state:
        st.session_state.value_function = None

    if "policy" not in st.session_state:
        st.session_state.policy = None

    if "agent_pos" not in st.session_state:
        st.session_state.agent_pos = (0, 0)

    if "training_log" not in st.session_state:
        st.session_state.training_log = []


def reset_session_state():

    st.session_state.training_running = False
    st.session_state.training_paused = False
    st.session_state.episode_count = 0
    st.session_state.total_steps = 0
    st.session_state.rewards_history = []
    st.session_state.steps_history = []
    st.session_state.epsilon_history = []
    st.session_state.q_table = None
    st.session_state.value_function = None
    st.session_state.policy = None
    st.session_state.agent_pos = (0, 0)
    st.session_state.training_log = []

    log_message("Session state reset complete.")


def log_message(message: str):

    timestamp = time.strftime("%H:%M:%S")
    st.session_state.training_log.append(f"[{timestamp}] {message}")



def get_environment_config(env_name: str) -> Dict[str, Any]:

    configs = {
        "GridWorld": {
            "grid_size": (5, 5),
            "start_pos": (0, 0),
            "goal_pos": (4, 4),
            "obstacles": [(1, 1), (2, 2)],
            "holes": [],
        },
        "FrozenLake": {
            "grid_size": (4, 4),
            "start_pos": (0, 0),
            "goal_pos": (3, 3),
            "obstacles": [],
            "holes": [(1, 1), (1, 3), (2, 3), (3, 0)],
        },
        "Cliff Walking": {
            "grid_size": (4, 12),
            "start_pos": (3, 0),
            "goal_pos": (3, 11),
            "obstacles": [],
            "holes": [],
        },
        "Taxi": {
            "grid_size": (5, 5),
            "start_pos": (2, 2),
            "goal_pos": None,
            "obstacles": [],
            "holes": [],
            "passenger_pos": (0, 0),
            "destination_pos": (4, 4),
        },
        "Racetrack": {
            "track_shape": "L",
            "start_pos": (0, 0),
        },
        "Catcher": {
            "screen_width": 400,
            "screen_height": 500,
            "paddle_width": 60,
        },
    }

    return configs.get(env_name, configs["GridWorld"])



def run_fast_training(params: Dict[str, Any]):

    algorithm = params["algorithm"]
    environment = params["environment"]
    episodes = params.get("episodes", 1000)
    gamma = params.get("gamma", 0.99)
    alpha = params.get("alpha", 0.1)
    epsilon = params.get("epsilon", 0.1)
    max_steps = params.get("max_steps", 100)

    log_message(f"Starting FAST training: {algorithm} on {environment}")
    log_message(f"Parameters: episodes={episodes}, gamma={gamma}, alpha={alpha}, epsilon={epsilon}")

    st.session_state.training_running = True

    progress_bar = st.progress(0, text="Initializing fast training...")
    status_text = st.empty()
    metrics_container = st.container()

    try:
        env = get_environment(environment)
    except ValueError:
        log_message(f"Environment {environment} not found, using PortalGrid")
        env = PortalGrid()

    actions = list(range(env.action_space_size))

    mc_algorithms = ["Monte Carlo First-visit", "Monte Carlo Every-visit",
                     "MC Epsilon-Greedy", "MC Exploring Starts"]

    if algorithm in ["Q-Learning", "SARSA", "TD(0)"]:
        agent = get_agent(algorithm, actions, alpha=alpha, gamma=gamma, epsilon=epsilon)
    elif algorithm == "n-Step TD":
        n_steps = params.get("n_steps", 3)
        agent = get_agent(algorithm, actions, n=n_steps, alpha=alpha, gamma=gamma, epsilon=epsilon)
    elif algorithm in mc_algorithms:
        agent = get_agent(algorithm, actions, gamma=gamma, epsilon=epsilon)
    elif algorithm in ["Policy Iteration", "Value Iteration"]:
        theta = params.get("theta", 0.0001)
        agent = get_agent(algorithm, actions, gamma=gamma, theta=theta)
    else:
        agent = QLearningAgent(actions, alpha=alpha, gamma=gamma, epsilon=epsilon)

    current_epsilon = epsilon
    epsilon_min = params.get("epsilon_min", 0.01)
    epsilon_decay = params.get("epsilon_decay", True)

    try:
        if algorithm in ["Policy Iteration", "Value Iteration"]:
            log_message(f"Running {algorithm} (Dynamic Programming)...")

            def dp_callback(iteration, V, policy):
                progress = min(1.0, (iteration + 1) / 100)
                progress_bar.progress(progress, text=f"{algorithm}: Iteration {iteration + 1}")
                status_text.markdown(f"""
                **Iteration:** {iteration + 1}
                **States:** {len(V)}
                **Converging...**
                """)

            policy, V = agent.train(env, callback=dp_callback)

            st.session_state.episode_count = agent.iterations
            st.session_state.total_steps = agent.iterations

            log_message(f"{algorithm} converged in {agent.iterations} iterations")

        else:
            for episode in range(episodes):
                if not st.session_state.training_running:
                    log_message("Training stopped by user.")
                    break

                state = env.reset()
                done = False
                episode_reward = 0
                episode_steps = 0

                while not done and episode_steps < max_steps:
                    action = agent.choose_action(state)

                    result = env.step(action)
                    next_state, reward, done = result[0], result[1], result[2]

                    if algorithm == "SARSA":
                        next_action = agent.choose_action(next_state)
                        agent.update(state, action, reward, next_state, next_action, done)
                    else:
                        agent.update(state, action, reward, next_state, done)

                    episode_reward += reward
                    episode_steps += 1
                    state = next_state

                if epsilon_decay:
                    current_epsilon = max(epsilon_min, epsilon * (0.995 ** episode))
                    agent.set_epsilon(current_epsilon)

                st.session_state.episode_count = episode + 1
                st.session_state.total_steps += episode_steps
                st.session_state.rewards_history.append(episode_reward)
                st.session_state.steps_history.append(episode_steps)
                st.session_state.epsilon_history.append(current_epsilon)

                progress = (episode + 1) / episodes
                if (episode + 1) % max(1, episodes // 10) == 0 or episode == episodes - 1:
                    progress_bar.progress(progress, text=f"Training: Episode {episode + 1}/{episodes}")
                    status_text.markdown(f"""
                    **Episode:** {episode + 1} / {episodes}
                    **Last Reward:** {episode_reward:.2f}
                    **States Learned:** {len(agent.Q)}
                    **Epsilon:** {current_epsilon:.4f}
                    """)

                if (episode + 1) % max(1, episodes // 10) == 0:
                    avg_reward = np.mean(st.session_state.rewards_history[-max(1, episodes // 10):])
                    log_message(f"Episode {episode + 1}: Avg Reward = {avg_reward:.2f}")

        st.session_state.trained_agent = agent
        st.session_state.trained_environment = environment
        st.session_state.trained_algorithm = algorithm

        progress_bar.progress(1.0, text="Training complete!")
        log_message(f"Training completed! Total: {st.session_state.episode_count}")

        if st.session_state.rewards_history:
            final_avg = np.mean(st.session_state.rewards_history[-100:])
            log_message(f"Final average reward (last 100): {final_avg:.2f}")

        with metrics_container:
            if algorithm in ["Policy Iteration", "Value Iteration"]:
                states_count = len(agent.V)
                st.success(f"Training Complete! {algorithm} converged with {states_count} states.")
            else:
                states_count = len(agent.Q)
                st.success(f"Training Complete! Agent has learned {states_count} states.")

            st.info("Click **'Watch Agent Play'** to see the trained agent in action!")

            col1, col2, col3 = st.columns(3)
            with col1:
                if algorithm in ["Policy Iteration", "Value Iteration"]:
                    st.metric("Iterations", st.session_state.episode_count)
                else:
                    st.metric("Episodes", st.session_state.episode_count)
            with col2:
                st.metric("States Learned", states_count)
            with col3:
                if st.session_state.rewards_history:
                    st.metric("Avg Reward (last 100)", f"{np.mean(st.session_state.rewards_history[-100:]):.2f}")
                else:
                    st.metric("Algorithm", algorithm[:10])

            st.markdown("---")
            st.subheader("Training Visualization")

            grid_size = getattr(env, 'grid_size', (5, 5))
            goal_pos = getattr(env, 'goal_pos', None)

            if algorithm in ["Policy Iteration", "Value Iteration"]:
                V = agent.get_value_function()
                policy = agent.get_policy()
            elif algorithm in ["TD(0)", "n-Step TD"]:
                V = agent.get_value_function()
                policy = {}
                if hasattr(env, 'grid_size'):
                    grid_size = env.grid_size
                    for state in V:
                        if isinstance(state, tuple) and len(state) >= 2:
                            row, col = state[0], state[1]
                            best_action = 0
                            best_value = float('-inf')
                            # Actions: 0=up, 1=right, 2=down, 3=left
                            neighbors = [
                                ((row - 1, col), 0),  # up
                                ((row, col + 1), 1),  # right
                                ((row + 1, col), 2),  # down
                                ((row, col - 1), 3),  # left
                            ]
                            for next_state, action in neighbors:
                                if next_state in V and V[next_state] > best_value:
                                    best_value = V[next_state]
                                    best_action = action
                            policy[state] = best_action
            elif algorithm in ["Monte Carlo First-visit", "Monte Carlo Every-visit",
                               "Monte Carlo With Exploring Starts", "Epsilon-greedy Monte Carlo"]:
                V = agent.get_value_function()
                policy = agent.get_policy()
            else:
                V = {}
                policy = {}
                for state in agent.Q:
                    if agent.Q[state]:
                        V[state] = max(agent.Q[state].values())
                        policy[state] = max(agent.Q[state], key=agent.Q[state].get)

            tab1, tab2, tab3, tab4 = st.tabs([
                "📈 Reward Curve",
                "🗺️ Value Function",
                "🧭 Policy",
                "📊 Full Summary"
            ])

            with tab1:
                if st.session_state.rewards_history:
                    fig = create_reward_plot(st.session_state.rewards_history)
                    st.pyplot(fig)
                else:
                    st.info("No reward data available (DP algorithms don't track per-episode rewards)")

            with tab2:
                if V:
                    fig = create_value_function_heatmap(V, grid_size, goal_pos)
                    st.pyplot(fig)
                else:
                    st.info("Value function not available")

            with tab3:
                if policy:
                    fig = create_policy_grid(policy, grid_size, goal_pos)
                    st.pyplot(fig)
                else:
                    st.info("Policy not available for prediction algorithms")

            with tab4:
                rewards = st.session_state.rewards_history or []
                lengths = st.session_state.steps_history or []
                epsilons = st.session_state.epsilon_history or []

                fig = create_combined_training_summary(
                    rewards=rewards,
                    lengths=lengths,
                    epsilons=epsilons,
                    V=V,
                    policy=policy,
                    grid_size=grid_size,
                    goal_pos=goal_pos,
                    algorithm_name=f"{algorithm} on {environment}"
                )
                st.pyplot(fig)

    except Exception as e:
        log_message(f"Training error: {str(e)}")
        st.error(f"Training error: {str(e)}")
        import traceback
        st.error(traceback.format_exc())

    finally:
        st.session_state.training_running = False



def run_watch_agent(params: Dict[str, Any]):
    if "trained_agent" not in st.session_state:
        st.warning("No trained agent found! Please click **'Train Fast'** first.")
        return

    agent = st.session_state.trained_agent
    environment = st.session_state.trained_environment
    algorithm = st.session_state.trained_algorithm

    watch_episodes = params.get("watch_episodes", 3)
    watch_speed = params.get("watch_speed", 0.1)
    max_steps = params.get("max_steps", 100)
    show_values = params.get("show_values", False)
    show_policy = params.get("show_policy", False)

    log_message(f"Watching trained {algorithm} agent on {environment}")
    log_message(f"Episodes: {watch_episodes}, Speed: {watch_speed}s delay")

    original_epsilon = agent.epsilon
    agent.set_epsilon(0.0)

    st.session_state.training_running = True

    progress_bar = st.progress(0, text="Starting visualization...")
    status_container = st.container()

    with status_container:
        col1, col2 = st.columns([2, 1])
        with col1:
            image_placeholder = st.empty()
        with col2:
            status_text = st.empty()
            metrics_placeholder = st.empty()

    try:
        env = get_environment(environment)
    except ValueError:
        env = PortalGrid()

    try:
        for episode in range(watch_episodes):
            if not st.session_state.training_running:
                log_message("Visualization stopped by user.")
                break

            state = env.reset()
            done = False
            episode_reward = 0
            episode_steps = 0

            while not done and episode_steps < max_steps:
                action = agent.choose_action(state)

                result = env.step(action)
                next_state, reward, done = result[0], result[1], result[2]

                episode_reward += reward
                episode_steps += 1

                render_data = env.get_render_data()

                value_map = None
                policy_map = None

                if (show_values or show_policy) and hasattr(env, 'grid_size'):
                    grid_size = env.grid_size
                    value_map = np.zeros(grid_size)
                    policy_map = np.zeros(grid_size, dtype=int)

                    for row in range(grid_size[0]):
                        for col in range(grid_size[1]):
                            if environment == "Escape the Phantom":
                                test_state = (row, col, render_data.get("phantom_pos", (0, 0))[0], render_data.get("phantom_pos", (0, 0))[1])
                            else:
                                test_state = (row, col)

                            if test_state in agent.Q and agent.Q[test_state]:
                                value_map[row, col] = max(agent.Q[test_state].values())
                                policy_map[row, col] = max(agent.Q[test_state], key=agent.Q[test_state].get)

                image = render_environment_frame(
                    environment, render_data, value_map, policy_map,
                    show_values, show_policy, params
                )
                image_placeholder.image(image, use_container_width=True)

                status_text.markdown(f"""
                **Watch Episode:** {episode + 1} / {watch_episodes}
                **Step:** {episode_steps}
                **Reward:** {episode_reward:.2f}
                **Done:** {'Yes' if done else 'No'}
                """)

                state = next_state

                time.sleep(watch_speed)

            st.session_state.episode_count += 1
            st.session_state.rewards_history.append(episode_reward)
            st.session_state.steps_history.append(episode_steps)

            progress = (episode + 1) / watch_episodes
            progress_bar.progress(progress, text=f"Episode {episode + 1}/{watch_episodes}")

            log_message(f"Watch Episode {episode + 1}: Reward = {episode_reward:.2f}, Steps = {episode_steps}")

            time.sleep(0.5)

        progress_bar.progress(1.0, text="Visualization complete!")

        with metrics_placeholder:
            st.success(f"Watched {watch_episodes} episodes!")
            if st.session_state.rewards_history:
                recent = st.session_state.rewards_history[-watch_episodes:]
                st.metric("Avg Reward", f"{np.mean(recent):.2f}")

        st.markdown("---")
        st.subheader("Watch Session Results")

        grid_size = getattr(env, 'grid_size', (5, 5))
        goal_pos = getattr(env, 'goal_pos', None)

        V = {}
        policy = {}
        algorithm = st.session_state.trained_algorithm
        
        if algorithm in ["Policy Iteration", "Value Iteration"]:
            V = agent.get_value_function()
            policy = agent.get_policy()
        elif algorithm in ["TD(0)", "n-Step TD"]:
            V = agent.get_value_function()
            if hasattr(env, 'grid_size'):
                for state in V:
                    if isinstance(state, tuple) and len(state) >= 2:
                        row, col = state[0], state[1]
                        best_action = 0
                        best_value = float('-inf')
                        neighbors = [
                            ((row - 1, col), 0),
                            ((row, col + 1), 1), 
                            ((row + 1, col), 2), 
                            ((row, col - 1), 3), 
                        ]
                        for next_state, action in neighbors:
                            if next_state in V and V[next_state] > best_value:
                                best_value = V[next_state]
                                best_action = action
                        policy[state] = best_action
        elif algorithm in ["Monte Carlo First-visit", "Monte Carlo Every-visit",
                           "Monte Carlo With Exploring Starts", "Epsilon-greedy Monte Carlo"]:
            V = agent.get_value_function()
            policy = agent.get_policy()
        else:
            if hasattr(agent, 'Q'):
                for state in agent.Q:
                    if agent.Q[state]:
                        V[state] = max(agent.Q[state].values())
                        policy[state] = max(agent.Q[state], key=agent.Q[state].get)

        tab1, tab2, tab3 = st.tabs([
            "📈 Rewards This Session",
            "🗺️ Value Function",
            "🧭 Learned Policy"
        ])

        with tab1:
            if st.session_state.rewards_history:
                fig = create_reward_plot(st.session_state.rewards_history)
                st.pyplot(fig)

        with tab2:
            if V:
                fig = create_value_function_heatmap(V, grid_size, goal_pos)
                st.pyplot(fig)

        with tab3:
            if policy:
                fig = create_policy_grid(policy, grid_size, goal_pos)
                st.pyplot(fig)

    except Exception as e:
        log_message(f"Visualization error: {str(e)}")
        st.error(f"Visualization error: {str(e)}")
        import traceback
        st.error(traceback.format_exc())

    finally:
        agent.set_epsilon(original_epsilon)
        st.session_state.training_running = False



def run_realtime_training(params: Dict[str, Any]):

    algorithm = params["algorithm"]
    environment = params["environment"]
    episodes = params.get("episodes", 100)
    gamma = params.get("gamma", 0.99)
    alpha = params.get("alpha", 0.1)
    epsilon = params.get("epsilon", 0.1)
    animation_speed = params.get("animation_speed", 0.5)
    max_steps = params.get("max_steps", 100)
    show_values = params.get("show_values", False)
    show_policy = params.get("show_policy", False)

    log_message(f"Starting {algorithm} training on {environment}")
    log_message(f"Parameters: gamma={gamma}, alpha={alpha}, epsilon={epsilon}")

    st.session_state.training_running = True

    progress_bar = st.progress(0, text="Initializing training...")
    status_container = st.container()

    with status_container:
        col1, col2 = st.columns([2, 1])
        with col1:
            image_placeholder = st.empty()
        with col2:
            status_text = st.empty()
            metrics_placeholder = st.empty()

    try:
        env = get_environment(environment)
    except ValueError:
        log_message(f"Environment {environment} not found, using PortalGrid")
        env = PortalGrid()

    actions = list(range(env.action_space_size))

    if algorithm in ["Q-Learning", "SARSA"]:
        agent = get_agent(algorithm, actions, alpha=alpha, gamma=gamma, epsilon=epsilon)
    else:
        agent = QLearningAgent(actions, alpha=alpha, gamma=gamma, epsilon=epsilon)

    current_epsilon = epsilon
    epsilon_min = params.get("epsilon_min", 0.01)
    epsilon_decay = params.get("epsilon_decay", True)

    try:
        for episode in range(episodes):
            if not st.session_state.training_running:
                log_message("Training stopped by user.")
                break

            state = env.reset()
            done = False
            episode_reward = 0
            episode_steps = 0

            while not done and episode_steps < max_steps:
                action = agent.choose_action(state)

                result = env.step(action)
                next_state, reward, done = result[0], result[1], result[2]

                if algorithm == "SARSA":
                    next_action = agent.choose_action(next_state)
                    agent.update(state, action, reward, next_state, next_action, done)
                else:
                    agent.update(state, action, reward, next_state, done)

                episode_reward += reward
                episode_steps += 1

                render_data = env.get_render_data()

                value_map = None
                policy_map = None

                if (show_values or show_policy) and hasattr(env, 'grid_size'):
                    grid_size = env.grid_size
                    value_map = np.zeros(grid_size)
                    policy_map = np.zeros(grid_size, dtype=int)

                    for row in range(grid_size[0]):
                        for col in range(grid_size[1]):
                            if environment == "Escape the Phantom":
                                test_state = (row, col, render_data.get("phantom_pos", (0, 0))[0], render_data.get("phantom_pos", (0, 0))[1])
                            else:
                                test_state = (row, col)

                            if test_state in agent.Q and agent.Q[test_state]:
                                value_map[row, col] = max(agent.Q[test_state].values())
                                policy_map[row, col] = max(agent.Q[test_state], key=agent.Q[test_state].get)

                image = render_environment_frame(
                    environment, render_data, value_map, policy_map,
                    show_values, show_policy, params
                )
                image_placeholder.image(image, use_container_width=True)

                state = next_state

                delay = 0.1 * (1 - animation_speed)
                if delay > 0:
                    time.sleep(delay)


            if epsilon_decay:
                current_epsilon = max(epsilon_min, epsilon * (0.995 ** episode))
                agent.set_epsilon(current_epsilon)

            st.session_state.episode_count = episode + 1
            st.session_state.total_steps += episode_steps
            st.session_state.rewards_history.append(episode_reward)
            st.session_state.steps_history.append(episode_steps)
            st.session_state.epsilon_history.append(current_epsilon)

            progress = (episode + 1) / episodes
            progress_bar.progress(progress, text=f"Training: Episode {episode + 1}/{episodes}")

            status_text.markdown(f"""
            **Episode:** {episode + 1}
            **Reward:** {episode_reward:.2f}
            **Steps:** {episode_steps}
            **Epsilon:** {current_epsilon:.4f}
            **States Learned:** {len(agent.Q)}
            """)

            if (episode + 1) % 50 == 0:
                avg_reward = np.mean(st.session_state.rewards_history[-50:])
                log_message(f"Episode {episode + 1}: Avg Reward = {avg_reward:.2f}")

        progress_bar.progress(1.0, text="Training complete!")
        log_message(f"Training completed. Total episodes: {st.session_state.episode_count}")

        if st.session_state.rewards_history:
            final_avg = np.mean(st.session_state.rewards_history[-100:])
            log_message(f"Final average reward (last 100): {final_avg:.2f}")

    except Exception as e:
        log_message(f"Training error: {str(e)}")
        st.error(f"Training error: {str(e)}")
        import traceback
        st.error(traceback.format_exc())

    finally:
        st.session_state.training_running = False


def render_environment_frame(env_name, render_data, value_map, policy_map,
                              show_values, show_policy, params):
    if env_name == "Portal Grid":
        return render_portal_grid(
            agent_pos=render_data.get("agent_pos", (0, 0)),
            grid_size=render_data.get("grid_size", (5, 5)),
            walls=render_data.get("walls", []),
            goal=render_data.get("goal_pos"),
            portal_entrance=render_data.get("portal_entrance", (1, 1)),
            portal_exit=render_data.get("portal_exit", (3, 3)),
            cell_size=80,
        )

    elif env_name == "Escape the Phantom":
        return render_escape(
            agent_pos=render_data.get("agent_pos", (0, 0)),
            phantom_pos=render_data.get("phantom_pos", (0, 3)),
            goal_pos=render_data.get("goal_pos", (3, 3)),
            grid_size=render_data.get("grid_size", (4, 4)),
            cell_size=90,
        )

    elif env_name == "Cliff Walking":
        return render_grid_env(
            agent_pos=render_data.get("agent_pos", (3, 0)),
            grid_size=render_data.get("grid_size", (4, 12)),
            walls=render_data.get("walls", []),
            holes=render_data.get("holes", []),
            goal=render_data.get("goal_pos"),
            cell_size=50,
            value_map=value_map if show_values else None,
            policy_map=policy_map if show_policy else None,
            show_values=show_values,
            show_policy=show_policy,
            style="cliff",
        )

    elif env_name == "Racetrack":
        return render_racetrack(
            agent_pos=render_data.get("agent_pos", (0, 0)),
            velocity=render_data.get("velocity", (0, 0)),
            track_map=render_data.get("track_map"),
            trajectory=render_data.get("trajectory", []),
            cell_size=15,
        )

    elif env_name == "Taxi":
        return render_taxi(
            taxi_pos=render_data.get("taxi_pos", (0, 0)),
            passenger_loc=render_data.get("passenger_loc", 0),
            destination=render_data.get("destination", 3),
            grid_size=render_data.get("grid_size", (5, 5)),
            cell_size=80,
        )

    elif env_name == "Catcher":
        return render_catcher(
            paddle_x=render_data.get("paddle_x", 200),
            fruit_x=render_data.get("fruit_x", 200),
            fruit_y=render_data.get("fruit_y", 50),
            width=400,
            height=500,
            paddle_width=60,
            score=render_data.get("score", 0),
            lives=render_data.get("lives", 3),
        )

    else:
        return render_portal_grid(
            agent_pos=(0, 0),
            grid_size=(5, 5),
            goal=(4, 4),
        )



def run_dp_training(params: Dict[str, Any]):

    algorithm = params["algorithm"]
    environment = params["environment"]
    gamma = params.get("gamma", 0.99)
    theta = params.get("theta", 1e-6)
    max_iterations = params.get("max_iterations", 1000)
    animation_speed = params.get("animation_speed", 0.5)

    log_message(f"Starting {algorithm} with gamma={gamma}, theta={theta}")

    env_config = get_environment_config(environment)
    grid_size = env_config.get("grid_size", (5, 5))
    goal_pos = env_config.get("goal_pos", (grid_size[0]-1, grid_size[1]-1))
    obstacles = env_config.get("obstacles", [])
    holes = env_config.get("holes", [])

    style_map = {
        "GridWorld": "classic",
        "FrozenLake": "frozen",
        "Cliff Walking": "cliff",
        "Taxi": "taxi",
    }
    style = style_map.get(environment, "classic")

    st.session_state.training_running = True

    progress_bar = st.progress(0, text=f"Running {algorithm}...")

    col1, col2 = st.columns([2, 1])
    with col1:
        image_placeholder = st.empty()
    with col2:
        status_text = st.empty()

    V = np.zeros(grid_size)
    policy = np.random.randint(0, 4, grid_size)

    try:
        for iteration in range(max_iterations):
            if not st.session_state.training_running:
                log_message("Iteration stopped by user.")
                break

            old_V = V.copy()

            for i in range(grid_size[0]):
                for j in range(grid_size[1]):
                    if goal_pos and (i, j) == goal_pos:
                        V[i, j] = 0.0
                    elif (i, j) in holes:
                        V[i, j] = -1.0
                    else:
                        neighbors = []
                        if i > 0 and (i-1, j) not in obstacles:
                            neighbors.append(V[i-1, j])
                        if i < grid_size[0]-1 and (i+1, j) not in obstacles:
                            neighbors.append(V[i+1, j])
                        if j > 0 and (i, j-1) not in obstacles:
                            neighbors.append(V[i, j-1])
                        if j < grid_size[1]-1 and (i, j+1) not in obstacles:
                            neighbors.append(V[i, j+1])

                        if neighbors:
                            V[i, j] = -0.01 + gamma * max(neighbors)

            delta = np.max(np.abs(V - old_V))

            for i in range(grid_size[0]):
                for j in range(grid_size[1]):
                    values = []
                    values.append(V[i-1, j] if i > 0 and (i-1, j) not in obstacles else -float('inf'))
                    values.append(V[i, j+1] if j < grid_size[1]-1 and (i, j+1) not in obstacles else -float('inf'))
                    values.append(V[i+1, j] if i < grid_size[0]-1 and (i+1, j) not in obstacles else -float('inf'))
                    values.append(V[i, j-1] if j > 0 and (i, j-1) not in obstacles else -float('inf'))
                    policy[i, j] = np.argmax(values)

            st.session_state.value_function = V.copy()
            st.session_state.policy = policy.copy()
            st.session_state.episode_count = iteration + 1

            image = render_grid_env(
                agent_pos=(0, 0),
                grid_size=grid_size,
                walls=obstacles,
                holes=holes,
                goal=goal_pos,
                cell_size=60,
                value_map=V,
                policy_map=policy,
                show_values=True,
                show_policy=True,
                style=style,
            )
            image_placeholder.image(image, use_container_width=True)

            progress = (iteration + 1) / max_iterations
            progress_bar.progress(progress, text=f"{algorithm}: Iteration {iteration + 1}")
            status_text.markdown(f"""
            **Iteration:** {iteration + 1}
            **Delta:** {delta:.8f}
            **Theta:** {theta:.0e}
            """)

            if delta < theta:
                log_message(f"Converged after {iteration + 1} iterations (delta = {delta:.2e})")
                progress_bar.progress(1.0, text=f"{algorithm} converged!")
                break

            if (iteration + 1) % 10 == 0:
                log_message(f"Iteration {iteration + 1}: delta = {delta:.6f}")

            time.sleep(0.05 * (1 - animation_speed))

        else:
            log_message(f"Reached max iterations ({max_iterations}) without convergence")

    except Exception as e:
        log_message(f"Error during {algorithm}: {str(e)}")
        st.error(f"Error: {str(e)}")

    finally:
        st.session_state.training_running = False

def main():

    initialize_session_state()

    params = render_sidebar()

    if params["action"] == "train_fast":
        if params["algorithm"] in ["Policy Iteration", "Value Iteration"]:
            run_dp_training(params)
        else:
            run_fast_training(params)

    elif params["action"] == "watch":
        run_watch_agent(params)

    elif params["action"] == "train":
        if params["algorithm"] in ["Policy Iteration", "Value Iteration"]:
            run_dp_training(params)
        else:
            run_fast_training(params)

    elif params["action"] == "stop":
        st.session_state.training_running = False
        log_message("Training stopped by user.")
        st.rerun()

    elif params["action"] == "reset":
        if "trained_agent" in st.session_state:
            del st.session_state.trained_agent
        if "trained_environment" in st.session_state:
            del st.session_state.trained_environment
        if "trained_algorithm" in st.session_state:
            del st.session_state.trained_algorithm
        reset_session_state()
        st.rerun()

    if st.session_state.training_running:
        st.markdown(
            '<div class="training-status training-active">'
            'Training in progress...'
            '</div>',
            unsafe_allow_html=True
        )

    render_main_layout(
        env_name=params["environment"],
        algorithm=params["algorithm"],
        params=params
    )


if __name__ == "__main__":
    main()