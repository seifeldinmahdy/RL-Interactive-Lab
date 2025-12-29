import streamlit as st
from typing import Dict, Any
from .explanations import HYPERPARAMETER_TOOLTIPS, ENVIRONMENT_DESCRIPTIONS


def render_sidebar() -> Dict[str, Any]:
    st.sidebar.title("RL Lab Controls")
    st.sidebar.markdown("---")

    st.sidebar.header("Environment")

    environments = [
        "Portal Grid",
        "Escape the Phantom",
        "Cliff Walking",
        "Racetrack",
        "Taxi",
        "Catcher"
    ]
    environment = st.sidebar.selectbox(
        "Select Environment",
        environments,
        index=0,
        help="Choose the environment for the agent to learn in."
    )

    with st.sidebar.expander("About this environment"):
        st.markdown(ENVIRONMENT_DESCRIPTIONS.get(environment, "No description available."))

    st.sidebar.markdown("---")

    st.sidebar.header("Algorithm")

    algorithms = [
        "Policy Iteration",
        "Value Iteration",
        "Monte Carlo First-visit",
        "Monte Carlo Every-visit",
        "Monte Carlo With Exploring Starts",
        "Epsilon-greedy Monte Carlo",
        "TD(0)",
        "n-Step TD",
        "SARSA",
        "Q-Learning"
    ]
    algorithm = st.sidebar.selectbox(
        "Select Algorithm",
        algorithms,
        index=9,
        help="Choose the RL algorithm to train the agent."
    )

    st.sidebar.markdown("---")

    st.sidebar.header("Hyperparameters")

    is_dp_algorithm = algorithm in ["Policy Iteration", "Value Iteration"]
    is_td_algorithm = algorithm in ["TD(0)", "n-Step TD", "SARSA", "Q-Learning"]
    is_mc_algorithm = algorithm in [
        "Monte Carlo First-visit",
        "Monte Carlo Every-visit",
        "Monte Carlo With Exploring Starts",
        "Epsilon-greedy Monte Carlo"
    ]
    is_nstep = algorithm == "n-Step TD"

    params = {
        "environment": environment,
        "algorithm": algorithm,
        "gamma": 0.99,
        "alpha": 0.1,
        "epsilon": 0.1,
        "theta": 1e-6,
        "episodes": 1000,
        "max_steps": 100,
        "n_steps": 4,
        "action": None,
        "show_values": True,
        "show_policy": True,
        "animation_speed": 0.5
    }

    params["gamma"] = st.sidebar.slider(
        "Gamma (Discount Factor)",
        min_value=0.0,
        max_value=1.0,
        value=0.99,
        step=0.01,
        help=HYPERPARAMETER_TOOLTIPS["gamma"]
    )

    if is_dp_algorithm:
        theta_exp = st.sidebar.slider(
            "Theta - Convergence (10^x)",
            min_value=-8,
            max_value=-2,
            value=-6,
            step=1,
            help=HYPERPARAMETER_TOOLTIPS["theta"]
        )
        params["theta"] = 10 ** theta_exp
        st.sidebar.caption(f"Current Theta value: {params['theta']:.0e}")

    if is_td_algorithm or is_mc_algorithm:
        params["alpha"] = st.sidebar.slider(
            "Alpha (Learning Rate)",
            min_value=0.01,
            max_value=1.0,
            value=0.1,
            step=0.01,
            help=HYPERPARAMETER_TOOLTIPS["alpha"]
        )

    if algorithm in ["SARSA", "Q-Learning", "Epsilon-greedy Monte Carlo"]:
        params["epsilon"] = st.sidebar.slider(
            "Epsilon (Exploration Rate)",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.01,
            help=HYPERPARAMETER_TOOLTIPS["epsilon"]
        )

        epsilon_decay = st.sidebar.checkbox(
            "Enable Epsilon-decay",
            value=True,
            help="Gradually reduce exploration over time"
        )
        params["epsilon_decay"] = epsilon_decay

        if epsilon_decay:
            params["epsilon_min"] = st.sidebar.slider(
                "Minimum Epsilon",
                min_value=0.01,
                max_value=params["epsilon"],
                value=0.01,
                step=0.01,
                help="Minimum exploration rate after decay"
            )

    if is_nstep:
        params["n_steps"] = st.sidebar.slider(
            "n (Number of steps)",
            min_value=1,
            max_value=20,
            value=4,
            step=1,
            help=HYPERPARAMETER_TOOLTIPS["n_steps"]
        )

    st.sidebar.markdown("---")

    st.sidebar.header("Training Settings")

    if not is_dp_algorithm:
        params["episodes"] = st.sidebar.number_input(
            "Number of Episodes",
            min_value=10,
            max_value=100000,
            value=1000,
            step=100,
            help=HYPERPARAMETER_TOOLTIPS["episodes"]
        )

        params["max_steps"] = st.sidebar.number_input(
            "Max Steps per Episode",
            min_value=10,
            max_value=10000,
            value=100,
            step=10,
            help=HYPERPARAMETER_TOOLTIPS["max_steps"]
        )
    else:
        params["max_iterations"] = st.sidebar.number_input(
            "Max Iterations",
            min_value=10,
            max_value=10000,
            value=1000,
            step=100,
            help="Maximum number of iterations for convergence"
        )

    st.sidebar.markdown("---")

    st.sidebar.header("Controls")

    if st.sidebar.button("Train", use_container_width=True, type="primary"):
        params["action"] = "train_fast"

    st.sidebar.markdown("---")

    st.sidebar.subheader("Watch Trained Agent")

    params["watch_episodes"] = st.sidebar.slider(
        "Episodes to Watch",
        min_value=1,
        max_value=10,
        value=3,
        step=1,
        help="Number of episodes to visualize"
    )

    params["watch_speed"] = st.sidebar.slider(
        "Playback Speed",
        min_value=0.01,
        max_value=0.5,
        value=0.1,
        step=0.01,
        help="Delay between steps (lower = faster)"
    )

    if st.sidebar.button("Watch Agent Play", use_container_width=True):
        params["action"] = "watch"

    st.sidebar.markdown("---")

    col1, col2 = st.sidebar.columns(2)

    with col1:
        if st.sidebar.button("Stop", use_container_width=True, type="secondary"):
            st.session_state.training_running = False
            params["action"] = "stop"

    with col2:
        if st.sidebar.button("Reset", use_container_width=True):
            params["action"] = "reset"

    st.sidebar.markdown("---")

    with st.sidebar.expander("Session Info"):
        st.write("**Current State:**")
        st.json({
            "training_running": st.session_state.get("training_running", False),
            "episode_count": st.session_state.get("episode_count", 0),
            "total_steps": st.session_state.get("total_steps", 0)
        })

    return params


def get_algorithm_category(algorithm: str) -> str:
    if algorithm in ["Policy Iteration", "Value Iteration"]:
        return "dp"
    elif algorithm in [
        "Monte Carlo First-visit",
        "Monte Carlo Every-visit",
        "Monte Carlo With Exploring Starts",
        "Epsilon-greedy Monte Carlo"
    ]:
        return "mc"
    elif algorithm in ["TD(0)", "n-Step TD", "SARSA", "Q-Learning"]:
        return "td"
    else:
        return "unknown"
