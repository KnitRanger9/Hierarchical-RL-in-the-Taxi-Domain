
# Hierarchical Reinforcement Learning on Taxi‑v3  
### Comparative Study of SMDP Q‑Learning vs. Intra‑Option Q‑Learning

---

## Authors & Contributions

**Teja Yelagandula (DA24M025)**  
- Implemented **Intra‑Option Q‑Learning** algorithm  
- Designed and conducted **hyperparameter sweeps** with Weights & Biases  
- Developed **BFS‑based option construction**

**Aritra Maji (DA24M004)**  
- Implemented **SMDP Q‑Learning** algorithm  
- Designed and performed **Q‑table snapshot experiments**  
- Analyzed **policy evolution and learning dynamics**

---

## Overview

This project investigates temporal abstraction in reinforcement learning by implementing and comparing two prominent algorithms: **SMDP Q‑Learning** and **Intra‑Option Q‑Learning**, applied to the classic `Taxi‑v3` environment from OpenAI Gym. The aim is to study how hierarchical reinforcement learning strategies improve learning efficiency using options (temporally extended actions).

---

## Core Ideas

- **Options**: We define four reusable “go‑to” navigation options that take the taxi to each landmark (R, G, Y, B) using breadth‑first search (BFS).  
- **Temporal Abstraction**: Both SMDP and Intra‑Option learning exploit these options differently for value updates.  
- **Hyperparameter Tuning**: Conducted via Weights & Biases to find the best α, ε₀, ε_decay, episode count, and max_steps for each algorithm.  
- **Learning Analysis**: Track and visualize Q‑table evolution, total rewards per episode, and policy formation over time.

---

## Project Structure

```

hierarchical-rl-taxi/
.
├── .github/
│   └── (GitHub Classroom feedback files)
├── Intra/
│   └── (Intra-Option implementation scripts & assets)
├── Smdp/
│   └── (SMDP Q-Learning implementation scripts & assets)
├── README.md
├── Training and hyper parameter tuning.py
├── intra_q_values.png
├── policy_analysis.txt
├── policy_option_go_to_B.png
├── policy_option_go_to_G.png
├── policy_option_go_to_R.png
├── policy_option_go_to_Y.png
├── smdp_q_values.png
├── taxi_options_q_learning.py
├── taxi_rl_1746172420.log
└── total_rewards.png


````

---

## Setup

1. **Run the experiments**  
   ```bash
   git clone https://github.com/DA6400-RL-JanMay2025/programming-assignment-03-rlpa3_da24m025_da24m004.git
   cd hierarchical-rl-taxi
   python training_and_hyperparameter_tuning.py
   python taxi_options_q_learning.py

````

````
## Results Summary

| Algorithm        | Best Avg. Reward | α     | ε₀    | ε\_decay | Episodes | max\_steps |
| ---------------- | ---------------- | ----- | ----- | -------- | -------- | ---------- |
| SMDP Q‑Learning  | –160             | 0.137 | 0.429 | 0.9953   | 13 000   | 450        |
| Intra‑Option Q‑L | **–140**         | 0.184 | 0.475 | 0.9952   | 11 500   | 400        |

* **Intra‑Option** shows faster convergence due to more frequent intra‑option updates.
* Reward shaping and curriculum learning are promising future directions.

---

## Visualizations

* `results/plots/total_rewards.png`
  Total reward per episode curve for both algorithms.
* `results/plots/intra_pass2_dest3.png`
  Q‑table evolution heatmaps (Intra‑Option, passenger at Y, destination at B).
* `results/plots/smdp_pass2_dest3.png`
  Q‑table evolution heatmaps (SMDP, passenger at Y, destination at B).
* `results/plots/policy_option_go_to_R.png`
  Heatmap of the “go‑to R” option policy.

---

## References

1. Sutton, Precup & Singh (1999). *Between MDPs and Semi‑MDPs: A Framework for Temporal Abstraction in Reinforcement Learning.*
2. Richardson & Sutton (1998). *Policy Search via Intra‑Option Learning.*

---

## GitHub Repository

[https://github.com/DA6400-RL-JanMay2025/programming-assignment-03-rlpa3\_da24m025\_da24m004](https://github.com/DA6400-RL-JanMay2025/programming-assignment-03-rlpa3_da24m025_da24m004)

```
```





