import streamlit as st
import numpy as np
from typing import Dict, Any, Optional
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.pygame_renderer import (
    get_renderer,
    render_grid_env,
    render_racetrack,
    render_catcher,
    render_taxi,
    render_portal_grid,
    render_escape,
)
from .explanations import ALGORITHM_EXPLANATIONS


def render_main_layout(env_name: str, algorithm: str, params: Dict[str, Any]) -> None:
    st.title("Reinforcement Learning Interactive Lab")
    st.markdown(f"**Environment:** `{env_name}` | **Algorithm:** `{algorithm}`")
    st.markdown("---")

    left_col, right_col = st.columns([2, 1])

    with left_col:
        render_visualization_panel(env_name, params)

    with right_col:
        render_metrics_panel(algorithm)

    render_algorithm_explanation(algorithm)

    render_info_tabs(env_name, algorithm, params)


def render_visualization_panel(env_name: str, params: Dict[str, Any]) -> None:
    st.subheader("Environment Visualization")

    viz_container = st.container(border=True)

    with viz_container:
        image_placeholder = st.empty()

        state = get_current_state(env_name)

        frame = render_environment(env_name, state, params)

        image_placeholder.image(frame, caption=f"Environment: {env_name}", use_container_width=True)

        st.session_state.image_placeholder = image_placeholder

        render_environment_caption(env_name)


def get_current_state(env_name: str) -> Dict[str, Any]:
    state = {
        "agent_pos": st.session_state.get("agent_pos", (0, 0)),
        "grid_size": st.session_state.get("grid_size", (5, 5)),
        "walls": st.session_state.get("walls", []),
        "holes": st.session_state.get("holes", []),
        "goal_pos": st.session_state.get("goal_pos", None),
        "value_map": st.session_state.get("value_function", None),
        "policy_map": st.session_state.get("policy", None),
        "velocity": st.session_state.get("velocity", (0, 0)),
        "trajectory": st.session_state.get("trajectory", []),
        "paddle_x": st.session_state.get("paddle_pos", 200),
        "fruit_x": st.session_state.get("fruit_x", 200),
        "fruit_y": st.session_state.get("fruit_y", 50),
        "score": st.session_state.get("game_score", 0),
        "lives": st.session_state.get("lives", 3),
        "passenger_loc": st.session_state.get("passenger_loc", 0),
        "destination": st.session_state.get("destination", 3),
    }

    if env_name == "Portal Grid":
        if state["goal_pos"] is None:
            state["goal_pos"] = (4, 4)
        state["grid_size"] = (5, 5)
        state["portal_entrance"] = (1, 1)
        state["portal_exit"] = (3, 3)

    elif env_name == "Escape the Phantom":
        state["grid_size"] = (4, 4)
        state["goal_pos"] = st.session_state.get("goal_pos", (3, 3))
        state["phantom_pos"] = st.session_state.get("phantom_pos", (0, 3))

    elif env_name == "Cliff Walking":
        state["grid_size"] = (4, 12)
        state["goal_pos"] = (3, 11)
        state["agent_pos"] = st.session_state.get("agent_pos", (3, 0))
        state["style"] = "cliff"

    elif env_name == "Taxi":
        state["grid_size"] = (5, 5)
        state["style"] = "taxi"

    elif env_name == "Racetrack":
        state["track_map"] = st.session_state.get("track_map", None)

    elif env_name == "Catcher":
        pass

    return state


def render_environment(env_name: str, state: Dict[str, Any], params: Dict[str, Any]) -> np.ndarray:
    if env_name == "Portal Grid":
        return render_portal_grid(
            agent_pos=state["agent_pos"],
            grid_size=state["grid_size"],
            walls=state.get("walls", []),
            goal=state.get("goal_pos"),
            portal_entrance=state.get("portal_entrance", (1, 1)),
            portal_exit=state.get("portal_exit", (3, 3)),
            cell_size=80,
        )

    elif env_name == "Escape the Phantom":
        return render_escape(
            agent_pos=state["agent_pos"],
            phantom_pos=state.get("phantom_pos", (0, 3)),
            goal_pos=state.get("goal_pos", (3, 3)),
            grid_size=state["grid_size"],
            cell_size=90,
        )

    elif env_name == "Cliff Walking":
        return render_grid_env(
            agent_pos=state["agent_pos"],
            grid_size=state["grid_size"],
            walls=state.get("walls", []),
            holes=state.get("holes", []),
            goal=state.get("goal_pos"),
            cell_size=80,
            value_map=state.get("value_map"),
            policy_map=state.get("policy_map"),
            show_values=params.get("show_values", False),
            show_policy=params.get("show_policy", False),
            style=state.get("style", "cliff"),
        )

    elif env_name == "Taxi":
        return render_taxi(
            taxi_pos=state["agent_pos"],
            passenger_loc=state.get("passenger_loc", 0),
            destination=state.get("destination", 3),
            grid_size=state["grid_size"],
            cell_size=80,
        )

    elif env_name == "Racetrack":
        return render_racetrack(
            agent_pos=state["agent_pos"],
            velocity=state.get("velocity", (0, 0)),
            track_map=state.get("track_map"),
            trajectory=state.get("trajectory", []),
            cell_size=15,
        )

    elif env_name == "Catcher":
        return render_catcher(
            paddle_x=state.get("paddle_x", 200),
            fruit_x=state.get("fruit_x", 200),
            fruit_y=state.get("fruit_y", 50),
            width=400,
            height=500,
            paddle_width=60,
            score=state.get("score", 0),
            lives=state.get("lives", 3),
        )

    else:
        return render_portal_grid(
            agent_pos=(0, 0),
            grid_size=(5, 5),
            goal=(4, 4),
        )


def render_environment_caption(env_name: str) -> None:

    captions = {
        "Portal Grid": "Blue: Agent | Green: Goal | Blue Ring: Portal IN | Orange Ring: Portal OUT",
        "Escape the Phantom": "Green: Survivor | Red Ghost: Phantom | Gold Star: Exit",
        "Cliff Walking": "Blue: Agent | Gold: Goal | Brown: Cliff",
        "Taxi": "Yellow: Taxi | Blue: Passenger | Colored zones: Depots",
        "Racetrack": "Red: Vehicle | Gold: Velocity | Green: Start | Red: Finish",
        "Catcher": "White: Paddle | Red: Fruit",
    }

    caption = captions.get(env_name, "")
    if caption:
        st.caption(caption)


def update_canvas(image_placeholder, env_name: str, state: Dict[str, Any],
                  params: Dict[str, Any]) -> None:

    frame = render_environment(env_name, state, params)

    image_placeholder.image(frame, use_container_width=True)


def render_metrics_panel(algorithm: str) -> None:

    st.subheader("Training Metrics")

    if "rewards_history" not in st.session_state:
        st.session_state.rewards_history = []
    if "steps_history" not in st.session_state:
        st.session_state.steps_history = []
    if "epsilon_history" not in st.session_state:
        st.session_state.epsilon_history = []

    with st.container(border=True):
        col1, col2 = st.columns(2)

        with col1:
            episode_count = st.session_state.get("episode_count", 0)
            st.metric(
                label="Episode",
                value=episode_count,
                delta=None
            )

        with col2:
            total_steps = st.session_state.get("total_steps", 0)
            st.metric(
                label="Total Steps",
                value=total_steps,
                delta=None
            )

        if st.session_state.rewards_history:
            last_reward = st.session_state.rewards_history[-1]
            avg_reward = np.mean(st.session_state.rewards_history[-100:])
            st.metric(
                label="Latest Reward",
                value=f"{last_reward:.2f}",
                delta=f"Avg(100): {avg_reward:.2f}"
            )
        else:
            st.metric(label="Latest Reward", value="--")

    st.markdown("**Reward Over Time**")

    if st.session_state.rewards_history:
        chart_data = {
            "Episode": list(range(1, len(st.session_state.rewards_history) + 1)),
            "Reward": st.session_state.rewards_history
        }
        st.line_chart(chart_data, x="Episode", y="Reward", height=200)
    else:
        st.info("Training data will appear here once training starts.")

    if algorithm in ["SARSA", "Q-Learning", "Epsilon-greedy Monte Carlo"]:
        if st.session_state.epsilon_history:
            st.markdown("**Exploration Rate (Epsilon)**")
            eps_data = {
                "Episode": list(range(1, len(st.session_state.epsilon_history) + 1)),
                "Epsilon": st.session_state.epsilon_history
            }
            st.line_chart(eps_data, x="Episode", y="Epsilon", height=150)


def render_algorithm_explanation(algorithm: str) -> None:

    with st.expander("How This Algorithm Works", expanded=False):
        explanation = ALGORITHM_EXPLANATIONS.get(
            algorithm,
            "No explanation available for this algorithm yet."
        )
        st.markdown(explanation)


def render_info_tabs(env_name: str, algorithm: str, params: Dict[str, Any]) -> None:

    st.markdown("---")

    tabs = st.tabs(["Q-Table/Values", "Debug Info", "Training Log"])

    with tabs[0]:
        render_qtable_tab(algorithm)

    with tabs[1]:
        render_debug_tab(params)

    with tabs[2]:
        render_training_log_tab()


def render_qtable_tab(algorithm: str) -> None:

    if "q_table" in st.session_state and st.session_state.q_table is not None:
        st.subheader("Q-Table")

        q_table = st.session_state.q_table

        if isinstance(q_table, np.ndarray) and q_table.size < 100:
            if len(q_table.shape) == 2:
                df_data = {
                    f"Action {i}": q_table[:, i]
                    for i in range(q_table.shape[1])
                }
                st.dataframe(df_data, use_container_width=True)
            else:
                st.write(q_table)
        else:
            st.info("Q-table is too large to display. Showing statistics:")
            if isinstance(q_table, np.ndarray):
                col1, col2, col3 = st.columns(3)
                col1.metric("Max Q", f"{np.max(q_table):.4f}")
                col2.metric("Min Q", f"{np.min(q_table):.4f}")
                col3.metric("Mean Q", f"{np.mean(q_table):.4f}")
    else:
        st.info("No Q-table available yet. Start training to see values.")

        if algorithm in ["Policy Iteration", "Value Iteration"]:
            if "value_function" in st.session_state and st.session_state.value_function is not None:
                st.subheader("Value Function")
                st.write(st.session_state.value_function)


def render_debug_tab(params: Dict[str, Any]) -> None:
    st.subheader("Current Parameters")
    safe_params = {k: str(v) if not isinstance(v, (int, float, bool, str, type(None)))
                   else v for k, v in params.items()}
    st.json(safe_params)

    st.subheader("Session State Keys")
    st.write(list(st.session_state.keys()))


def render_training_log_tab() -> None:
    if "training_log" not in st.session_state:
        st.session_state.training_log = []

    st.subheader("Training Log")

    if st.session_state.training_log:
        log_text = "\n".join(st.session_state.training_log[-100:])
        st.text_area("Log Output", log_text, height=300, disabled=True)
    else:
        st.info("Training log will appear here once training starts.")

    if st.button("Clear Log"):
        st.session_state.training_log = []
        st.rerun()
