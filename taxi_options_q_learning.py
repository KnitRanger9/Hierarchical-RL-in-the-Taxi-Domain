import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import deque
from matplotlib.colors import ListedColormap

# ─────────────────────────────────────────────────────────────────────────────
# 1) ENV & DECODING
# ─────────────────────────────────────────────────────────────────────────────
env = gym.make("Taxi-v3")
n_states = env.observation_space.n
n_actions = env.action_space.n
n_options = 4  # R, G, Y, B

locations = {"R": (0, 0), "G": (0, 4), "Y": (4, 0), "B": (4, 4)}

def decode_state(s):
    r = s // 100
    c = (s // 20) % 5
    p = (s // 4) % 5
    d = s % 4
    return r, c, p, d

# ─────────────────────────────────────────────────────────────────────────────
# 2) “GO‐TO” OPTIONS VIA BFS SHORTEST PATH
# ─────────────────────────────────────────────────────────────────────────────
def compute_shortest_path_action(state, target, env):
    r, c, _, _ = decode_state(state)
    if (r, c) == target:
        return None
    visited = {(r, c)}
    queue = deque([(r, c, [])])
    dirs = [(1,0),(-1,0),(0,1),(0,-1)]
    amap = {0:0,1:1,2:2,3:3}
    while queue:
        rr, cc, path = queue.popleft()
        for i, (dr,dc) in enumerate(dirs):
            nr, nc = rr+dr, cc+dc
            if (0<=nr<5 and 0<=nc<5 and (nr,nc) not in visited
                and env.desc[nr+1,2*nc+1]!=b"|"):
                if (nr,nc)==target:
                    return amap[i] if not path else path[0]
                visited.add((nr,nc))
                queue.append((nr,nc,path+[amap[i]]))
    return 0

def construct_option(target):
    pol = {}
    for s in range(n_states):
        r,c,_,_ = decode_state(s)
        pol[s] = None if (r,c)==target else compute_shortest_path_action(s, target, env)
    return pol

options = {
    0: construct_option(locations["R"]),
    1: construct_option(locations["G"]),
    2: construct_option(locations["Y"]),
    3: construct_option(locations["B"]),
}

# ─────────────────────────────────────────────────────────────────────────────
# 3) INTRA‐OPTION & SMDP UPDATE LOOPS (with snapshots)
# ─────────────────────────────────────────────────────────────────────────────
def intra_option_q_learning(env, options, α, γ, ε0, ε_decay,
                            episodes, max_steps, snapshot_interval=1000):
    Q = np.zeros((n_states, n_options))
    rewards = []
    q_history = []
    ε = ε0

    for ep in range(episodes):
        s, _ = env.reset()
        total_r, done, steps = 0, False, 0

        while not done and steps < max_steps:
            if np.random.rand() < ε:
                o = np.random.randint(n_options)
            else:
                o = Q[s].argmax()

            a = options[o][s]
            while a is not None and steps < max_steps:
                s2, r, term, trunc, _ = env.step(a)
                done = term or trunc
                total_r += r
                steps += 1

                # intra‐option TD update
                if options[o][s2] is None or done:
                    target = Q[s2].max()
                else:
                    target = Q[s2, o]
                Q[s, o] += α*(r + γ*target - Q[s, o])

                # also update any other option using the same primitive
                for o2 in range(n_options):
                    if options[o2][s] == a:
                        if options[o2][s2] is None or done:
                            t2 = Q[s2].max()
                        else:
                            t2 = Q[s2, o2]
                        Q[s, o2] += α*(r + γ*t2 - Q[s, o2])

                s = s2
                a = options[o][s]
                if done: break

            # option terminated without reaching goal
            if a is None:
                s = s2

        # decay & record
        ε = max(ε*ε_decay, 0.01)
        rewards.append(total_r)

        if (ep+1) % snapshot_interval == 0 or ep == episodes-1:
            q_history.append(Q.copy())

    return Q, rewards, q_history


def smdp_q_learning(env, options, α, γ, ε0, ε_decay,
                    episodes, max_steps, snapshot_interval=1000):
    Q = np.zeros((n_states, n_options))
    rewards = []
    q_history = []
    ε = ε0

    for ep in range(episodes):
        s, _ = env.reset()
        total_r, done, steps = 0, False, 0

        while not done and steps < max_steps:
            if np.random.rand() < ε:
                o = np.random.randint(n_options)
            else:
                o = Q[s].argmax()

            r_sum, o_steps = 0, 0
            s0 = s

            while o_steps < max_steps:
                a = options[o][s]
                if a is None: break
                s, r, term, trunc, _ = env.step(a)
                done = term or trunc
                r_sum += r
                o_steps += 1
                steps  += 1
                if done: break

            # SMDP update
            if not done:
                Q[s0, o] += α*(r_sum + (γ**o_steps)*Q[s].max() - Q[s0, o])
            else:
                Q[s0, o] += α*(r_sum - Q[s0, o])

            total_r += r_sum

        ε = max(ε*ε_decay, 0.01)
        rewards.append(total_r)

        if (ep+1) % snapshot_interval == 0 or ep == episodes-1:
            q_history.append(Q.copy())

    return Q, rewards, q_history

# ─────────────────────────────────────────────────────────────────────────────
# 4) BEAUTIFIED PLOTS (unchanged)
# ─────────────────────────────────────────────────────────────────────────────
def plot_option_policy(pol, name):
    arrow = {0:"↓",1:"↑",2:"→",3:"←",None:"•"}
    cmap  = ListedColormap(["#1b9e77","#d95f02","#7570b3","#e7298a","#66a61e"])
    idx   = np.zeros((5,5),int)
    ann   = np.full((5,5), "",object)
    for s in range(n_states):
        r,c,_,_ = decode_state(s)
        a = pol[s]
        idx[r,c] = {0:0,1:1,2:2,3:3,None:4}[a]
        ann[r,c] = arrow[a]
    fig,ax = plt.subplots(figsize=(6,6))
    sns.heatmap(idx, annot=ann, fmt="", cmap=cmap, cbar=False,
                annot_kws={"size":24}, linewidths=0.5, linecolor="k", ax=ax)
    ax.set_title(f"Option → {name}",fontsize=16)
    ax.set_xlabel("Column"); ax.set_ylabel("Row"); ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(f"policy_option_go_to_{name}.png",dpi=200)
    plt.close()

def plot_q_values_and_policy(Q, p_loc, d_loc, fname, algo):
    amap = {0:"R",1:"G",2:"Y",3:"B"}
    vals = [Q[s].max() for s in range(n_states)
            if decode_state(s)[2]==p_loc and decode_state(s)[3]==d_loc]
    if not vals: return
    vmin,vmax = min(vals), max(vals)
    grid = np.full((5,5), np.nan)
    ann  = np.full((5,5), "", object)
    for s in range(n_states):
        r,c,pl,dl = decode_state(s)
        if pl==p_loc and dl==d_loc:
            grid[r,c] = Q[s].max()
            ann[r,c]  = amap[Q[s].argmax()]
    fig,ax = plt.subplots(figsize=(7,6))
    sns.heatmap(grid, cmap="RdYlBu_r", vmin=vmin, vmax=vmax, center=(vmin+vmax)/2,
                annot=ann, fmt="", annot_kws={"size":16,"weight":"bold","color":"white"},
                linewidths=0.5, linecolor="k", cbar_kws={"label":"Q-value"}, ax=ax)
    title = f"{algo.replace('_',' ').title()}\nP={amap[p_loc]} D={amap[d_loc]}"
    ax.set_title(title,fontsize=14); ax.invert_yaxis()
    ax.set_xlabel("Column"); ax.set_ylabel("Row")
    plt.tight_layout()
    plt.savefig(fname,dpi=200)
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# 5) HYPERPARAMETERS & RUN
# ─────────────────────────────────────────────────────────────────────────────
alpha_i, gamma_i = 0.1844496207985803, 0.99
eps0_i, epsd_i   = 0.4751784409243449, 0.9952161657598426
alpha_s, gamma_s = 0.13687490896415477, 0.99
eps0_s, epsd_s   = 0.4286948321173783, 0.9953138544886132
epi_i, max_i     = 11500, 400
epi_s, max_s     = 13000, 450
snapshot_interval = 1000

# train and collect snapshots
Q_intra, R_intra, Q_intra_hist = intra_option_q_learning(
    env, options,
    alpha_i, gamma_i,
    eps0_i, epsd_i,
    epi_i, max_i,
    snapshot_interval=snapshot_interval
)
Q_smdp, R_smdp, Q_smdp_hist   = smdp_q_learning(
    env, options,
    alpha_s, gamma_s,
    eps0_s, epsd_s,
    epi_s, max_s,
    snapshot_interval=snapshot_interval
)

# plot each option’s static policy
for idx, name in enumerate(["R","G","Y","B"]):
    plot_option_policy(options[idx], name)

# sample pairs
samples = [(0,1),(2,3)]

# now generate Q‐heatmaps for _each_ snapshot
for hist, algo, prefix in [
    (Q_intra_hist, "intra_option_q_learning", "intra"),
    (Q_smdp_hist,   "smdp_q_learning",        "smdp")
]:
    for i, Q_snap in enumerate(hist):
        ep_num = min((i+1)*snapshot_interval, epi_i if prefix=="intra" else epi_s)
        for p_loc,d_loc in samples:
            fname = f"{prefix}_ep{ep_num}_pass{p_loc}_dest{d_loc}.png"
            plot_q_values_and_policy(Q_snap, p_loc, d_loc, fname, algo)
