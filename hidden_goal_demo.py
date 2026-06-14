"""Hidden-goal demo: agent must FIND the goal (sight radius 2), then go to it.

Two hidden state factors:
  - position (known, controlled)
  - goal_loc (unknown to agent, static)
Observation 'goal_obs' mimics limited sight: tells goal direction only within 2 cells.
"""
import matplotlib
matplotlib.use("Agg")

import numpy as np
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import matplotlib.pyplot as plt

from pymdp.distribution import compile_model
from pymdp.agent import Agent
from pymdp.envs import PymdpEnv, rollout
from pymdp.planning.si import si_policy_search
from pymdp.planning.visualize import visualize_beliefs

N = 6
positions = [f"p{i}" for i in range(N)]
moves = ["stay", "move_left", "move_right"]
goal_obs_labels = ["not_visible", "goal_left", "goal_right", "goal_here"]
SIGHT = 2
TRUE_GOAL = 5

model_description = {
    "observations": {
        "position_obs": {"elements": positions, "depends_on": ["position"]},
        "goal_obs": {"elements": goal_obs_labels, "depends_on": ["position", "goal_loc"]},
    },
    "controls": {
        "move": {"elements": moves},
        "null": {"elements": ["noop"]},  # goal_loc is uncontrollable but needs a dummy control
    },
    "states": {
        "position": {"elements": positions, "depends_on": ["position"], "controlled_by": ["move"]},
        "goal_loc": {"elements": positions, "depends_on": ["goal_loc"], "controlled_by": ["null"]},
    },
}
model = compile_model(model_description)

# --- A: proprioception is perfect; goal sight is limited to SIGHT cells ---
model.A["position_obs"].data = jnp.eye(N)

Ag = np.zeros((len(goal_obs_labels), N, N))  # (obs, position, goal_loc)
for p in range(N):
    for g in range(N):
        if g == p:
            Ag[3, p, g] = 1.0          # goal_here
        elif 0 < g - p <= SIGHT:
            Ag[2, p, g] = 1.0          # goal_right
        elif 0 < p - g <= SIGHT:
            Ag[1, p, g] = 1.0          # goal_left
        else:
            Ag[0, p, g] = 1.0          # not_visible
model.A["goal_obs"].data = jnp.array(Ag)

# --- B: movement on the line (with edge saturation); goal never moves ---
Bp = np.zeros((N, N, len(moves)))  # (to, from, action)
for f in range(N):
    Bp[f, f, 0] = 1.0                       # stay
    Bp[max(f - 1, 0), f, 1] = 1.0           # move_left
    Bp[min(f + 1, N - 1), f, 2] = 1.0       # move_right
model.B["position"].data = jnp.array(Bp)
model.B["goal_loc"].data = jnp.eye(N)[..., None]  # identity, single noop action

# --- C: prefer to observe "goal_here". That's the entire goal spec. ---
model.C["goal_obs"]["goal_here"] = 2.0

# --- D: agent KNOWS it starts at p0, has NO IDEA where the goal is ---
model.D["position"].data = jnp.eye(N)[0]
model.D["goal_loc"].data = jnp.ones(N) / N   # uniform = total ignorance

agent = Agent(**model, gamma=10)

# --- env gets the TRUE state of the world: goal actually at p5 ---
import copy
env_model = copy.deepcopy(model)
env_model.D["goal_loc"].data = jnp.eye(N)[TRUE_GOAL]
env = PymdpEnv(**env_model)

last, info = rollout(agent, env, num_timesteps=8, rng_key=jr.PRNGKey(0),
                     policy_search=si_policy_search(horizon=4))

# --- narrate the rollout ---
pos_seq = info["observation"][0][0, :, 0]
goal_seq = info["observation"][1][0, :, 0]
act_seq = info["action"][0, :, 0]
qs_goal = info["qs"][1][0]  # belief over goal_loc per timestep

print(f"{'t':>2} {'position':>9} {'sees':>12} {'action':>11}   belief over goal location")
for t in range(len(pos_seq)):
    belief = " ".join(f"{float(b):.2f}" for b in qs_goal[t])
    act = moves[int(act_seq[t])] if t < len(act_seq) else "-"
    print(f"{t:>2} {positions[int(pos_seq[t])]:>9} {goal_obs_labels[int(goal_seq[t])]:>12} {act:>11}   [{belief}]")

visualize_beliefs(info, model=model)
plt.savefig("/tmp/hidden_goal_beliefs.png", dpi=100, bbox_inches="tight")
print("\nbeliefs heatmap saved")
