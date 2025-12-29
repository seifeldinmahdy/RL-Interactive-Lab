import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import io


def create_reward_plot(rewards, window=50):
    fig, ax = plt.subplots(figsize=(10, 4))

    episodes = list(range(1, len(rewards) + 1))

    ax.plot(episodes, rewards, alpha=0.3, color='blue', label='Raw Reward')

    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(rewards) + 1), moving_avg,
                color='red', linewidth=2, label=f'Moving Avg ({window} eps)')

    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title('Training Reward Curve', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def create_episode_length_plot(lengths, window=50):
    fig, ax = plt.subplots(figsize=(10, 4))

    episodes = list(range(1, len(lengths) + 1))

    ax.plot(episodes, lengths, alpha=0.3, color='green', label='Steps per Episode')

    if len(lengths) >= window:
        moving_avg = np.convolve(lengths, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(lengths) + 1), moving_avg,
                color='darkgreen', linewidth=2, label=f'Moving Avg ({window} eps)')

    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Steps', fontsize=12)
    ax.set_title('Episode Length Over Time', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def create_epsilon_decay_plot(epsilons):
    fig, ax = plt.subplots(figsize=(10, 4))

    episodes = list(range(1, len(epsilons) + 1))
    ax.plot(episodes, epsilons, color='purple', linewidth=2)

    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Epsilon (ε)', fontsize=12)
    ax.set_title('Exploration Rate Decay', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(epsilons) * 1.1)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def create_value_function_heatmap(V, grid_size, goal_pos=None):
    rows, cols = grid_size

    if isinstance(V, dict):
        value_array = np.zeros((rows, cols))
        for state, value in V.items():
            if isinstance(state, tuple) and len(state) >= 2:
                r, c = state[0], state[1]
                if 0 <= r < rows and 0 <= c < cols:
                    value_array[r, c] = value
    else:
        value_array = V

    fig, ax = plt.subplots(figsize=(8, 6))

    cmap = LinearSegmentedColormap.from_list('value_cmap',
        ['#d73027', '#fee08b', '#1a9850'])

    im = ax.imshow(value_array, cmap=cmap, aspect='equal')

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Value V(s)', fontsize=12)

    for i in range(rows):
        for j in range(cols):
            value = value_array[i, j]
            text_color = 'white' if abs(value) > (value_array.max() - value_array.min()) / 2 else 'black'
            ax.text(j, i, f'{value:.1f}', ha='center', va='center',
                   fontsize=8, color=text_color, fontweight='bold')

    if goal_pos:
        ax.plot(goal_pos[1], goal_pos[0], 'y*', markersize=20, markeredgecolor='black')

    ax.set_xlabel('Column', fontsize=12)
    ax.set_ylabel('Row', fontsize=12)
    ax.set_title('Value Function Heatmap', fontsize=14, fontweight='bold')
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))

    plt.tight_layout()
    return fig


def create_policy_grid(policy, grid_size, goal_pos=None):
    rows, cols = grid_size

    fig, ax = plt.subplots(figsize=(8, 6))

    for i in range(rows + 1):
        ax.axhline(y=i, color='gray', linewidth=0.5)
    for j in range(cols + 1):
        ax.axvline(x=j, color='gray', linewidth=0.5)

    arrow_dx = {0: 0, 1: 0.3, 2: 0, 3: -0.3}
    arrow_dy = {0: -0.3, 1: 0, 2: 0.3, 3: 0}
    arrow_symbols = {0: '↑', 1: '→', 2: '↓', 3: '←'}

    for state, action in policy.items():
        if isinstance(state, tuple) and len(state) >= 2:
            r, c = state[0], state[1]
            if 0 <= r < rows and 0 <= c < cols:
                ax.annotate('', xy=(c + 0.5 + arrow_dx[action], r + 0.5 + arrow_dy[action]),
                           xytext=(c + 0.5, r + 0.5),
                           arrowprops=dict(arrowstyle='->', color='blue', lw=2))

    if goal_pos:
        ax.add_patch(plt.Rectangle((goal_pos[1], goal_pos[0]), 1, 1,
                                   color='gold', alpha=0.7))
        ax.text(goal_pos[1] + 0.5, goal_pos[0] + 0.5, '★',
               ha='center', va='center', fontsize=20, color='darkgreen')

    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)
    ax.set_xlabel('Column', fontsize=12)
    ax.set_ylabel('Row', fontsize=12)
    ax.set_title('Learned Policy (Arrows)', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')

    plt.tight_layout()
    return fig


def create_combined_training_summary(rewards, lengths, epsilons, V, policy,
                                     grid_size, goal_pos=None, algorithm_name=""):
    fig = plt.figure(figsize=(16, 10))

    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, :2])
    episodes = list(range(1, len(rewards) + 1))
    ax1.plot(episodes, rewards, alpha=0.3, color='blue', label='Raw')
    if len(rewards) >= 50:
        moving_avg = np.convolve(rewards, np.ones(50)/50, mode='valid')
        ax1.plot(range(50, len(rewards) + 1), moving_avg,
                color='red', linewidth=2, label='Avg (50)')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Reward Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 2])
    if epsilons:
        ax2.plot(range(1, len(epsilons) + 1), epsilons, color='purple', linewidth=2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Epsilon')
    ax2.set_title('Exploration Decay')
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 0])
    rows, cols = grid_size
    value_array = np.zeros((rows, cols))
    if isinstance(V, dict):
        for state, value in V.items():
            if isinstance(state, tuple) and len(state) >= 2:
                r, c = state[0], state[1]
                if 0 <= r < rows and 0 <= c < cols:
                    value_array[r, c] = value
    else:
        value_array = V
    im = ax3.imshow(value_array, cmap='RdYlGn', aspect='equal')
    plt.colorbar(im, ax=ax3, shrink=0.8)
    ax3.set_title('Value Function')
    if goal_pos:
        ax3.plot(goal_pos[1], goal_pos[0], 'y*', markersize=15)

    ax4 = fig.add_subplot(gs[1, 1])
    for i in range(rows + 1):
        ax4.axhline(y=i, color='gray', linewidth=0.5)
    for j in range(cols + 1):
        ax4.axvline(x=j, color='gray', linewidth=0.5)

    arrow_dx = {0: 0, 1: 0.3, 2: 0, 3: -0.3}
    arrow_dy = {0: -0.3, 1: 0, 2: 0.3, 3: 0}

    for state, action in policy.items():
        if isinstance(state, tuple) and len(state) >= 2:
            r, c = state[0], state[1]
            if 0 <= r < rows and 0 <= c < cols:
                ax4.annotate('', xy=(c + 0.5 + arrow_dx[action], r + 0.5 + arrow_dy[action]),
                           xytext=(c + 0.5, r + 0.5),
                           arrowprops=dict(arrowstyle='->', color='blue', lw=1.5))

    ax4.set_xlim(0, cols)
    ax4.set_ylim(rows, 0)
    ax4.set_title('Policy Arrows')
    ax4.set_aspect('equal')

    ax5 = fig.add_subplot(gs[1, 2])
    ax5.plot(range(1, len(lengths) + 1), lengths, alpha=0.3, color='green')
    if len(lengths) >= 50:
        moving_avg = np.convolve(lengths, np.ones(50)/50, mode='valid')
        ax5.plot(range(50, len(lengths) + 1), moving_avg,
                color='darkgreen', linewidth=2)
    ax5.set_xlabel('Episode')
    ax5.set_ylabel('Steps')
    ax5.set_title('Episode Length')
    ax5.grid(True, alpha=0.3)

    fig.suptitle(f'Training Summary: {algorithm_name}', fontsize=16, fontweight='bold')

    plt.tight_layout()
    return fig


def fig_to_image(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)

    from PIL import Image
    img = Image.open(buf)
    img_array = np.array(img)

    plt.close(fig)
    buf.close()

    return img_array
