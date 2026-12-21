# Transformer-Based Trajectory Planning for Autonomous Driving

A personal project exploring learning-based trajectory planning using a Transformer, Behavior Cloning (BC), and Proximal Policy Optimization (PPO), from HighwayEnv training to closed-loop driving in Autoware and AWSIM.

## AWSIM Driving Demonstration

[![AWSIM and Autoware PPO demonstration — click to watch](demo/PPO_AWSIM_preview.jpg)](demo/PPO_AWSIM_Demo.mp4)

[Watch or download the full demonstration (83 seconds)](demo/PPO_AWSIM_Demo.mp4)

The demonstration shows the low-speed PPO planner operating in the Shinjuku map, with RViz visualization, AWSIM vehicle motion, and live trajectory selection logs. The learned planner supplies trajectory references to Autoware's existing control stack rather than directly commanding the actuators.

## Project Overview

The project was developed in three stages:

1. High-speed trajectory planning in HighwayEnv using expert demonstrations and reinforcement learning.
2. Low-speed model adaptation with mixed-traffic and lane-recovery scenarios.
3. ROS 2 integration of the low-speed model with Autoware and AWSIM.

## System Architecture

```mermaid
flowchart TD
    A[IDM and MOBIL expert demonstrations] --> B[Behavior cloning]
    B --> C[Transformer policy]
    C --> D[PPO fine-tuning in HighwayEnv]
    D --> E[Trained low-speed actor]
    F[AWSIM / Autoware localization and perception] --> G[Observation adapter]
    L[Lanelet2 map] --> G
    G --> E
    E --> H[PPO trajectory candidate]
    H --> I[Trajectory supervision and selection]
    J[Native Autoware trajectory] --> I
    I --> K[Planning validator]
    K --> M[MPC lateral and longitudinal control]
    M --> N[AWSIM vehicle]
    N --> F
```

## Model and Training

The Transformer takes ego history, surrounding vehicle history, and local road geometry as inputs. It predicts five future waypoints rather than direct actuator commands.

| Input / output | Shape | Description |
|---|---|---|
| Ego history | (10, 4) | Speed, acceleration, yaw rate and lane offset |
| Agent history | (10, 4, 7) | Relative position, motion, orientation and presence |
| Road points | (48, 8) | Local geometry, speed limits and road features |
| Trajectory | (5, 3) | Relative longitudinal position, lateral position and target speed |

| Parameter | High-speed | Low-speed |
|---|---:|---:|
| Physics frequency | 15 Hz | 15 Hz |
| Policy frequency | 5 Hz | 5 Hz |
| Waypoint interval | 0.4 s | 0.4 s |
| Prediction horizon | 2 s | 2 s |
| Model speed range | 0–40 m/s | 0–5 m/s |

Expert demonstrations initialize the policy through BC. PPO then fine-tunes the actor with a separate critic and Gaussian exploration. The high-speed actor predicts waypoint values directly, while the low-speed actor predicts latent acceleration and curvature and integrates them into a trajectory. The HighwayEnv follower is separate from the Autoware MPC implementation.

## Training Results

### High-Speed PPO

![High-speed PPO training reward](results/highway/ppo_runs_1000/ppo_reward_plot.png)

![High-speed PPO evaluation reward](results/highway/ppo_runs_1000/ppo_evaluation_reward.png)

The mean evaluation reward increased from approximately 95.1 at episode 50 to 101.2 at episode 950, an improvement of about 6.4% relative to the first plotted evaluation. Training reward remained variable across episodes. The improvement is in the defined reward function, not a measured improvement in driving safety or a comparison against the BC-only policy.

[Evaluation data](results/highway/ppo_runs_1000/evaluation.csv) · [Training history](results/highway/ppo_runs_1000/training_episodes.csv) · [Configuration](results/highway/ppo_runs_1000/config.json)

### Low-Speed PPO

![Low-speed PPO training reward](results/low_speed/ppo_runs_low_speed_recovery_100/ppo_reward_plot.png)

![Low-speed PPO evaluation reward](results/low_speed/ppo_runs_low_speed_recovery_100/ppo_evaluation_reward.png)

The BC-initialized policy obtained a mean evaluation reward of approximately 127.1. PPO improved it to about 130.4 at episode 20 (+2.6%), but the evaluation reward subsequently declined to about 115.9 at episode 100. The best checkpoint, rather than the final checkpoint, was used for the AWSIM integration. The cause of later degradation has not been isolated; reward design, exploration, and policy optimization remain topics for further experiments.

[Evaluation data](results/low_speed/ppo_runs_low_speed_recovery_100/evaluation.csv) · [Training history](results/low_speed/ppo_runs_low_speed_recovery_100/training_episodes.csv) · [Configuration](results/low_speed/ppo_runs_low_speed_recovery_100/config.json)

## Autoware Integration

| Module | Responsibility |
|---|---|
| `lanelet_utils.py` | Lanelet geometry and local road features |
| `observation_adapter.py` | ROS 2 localization and perception to model observations |
| `ppo_inference.py` | Model inference and ego-to-map trajectory conversion |
| `trajectory_safety_filter.py` | Trajectory geometry, timing, and kinematic constraints |
| `ppo_planner_node.py` | Trajectory selection, Autoware feedback monitoring and fault handling |

Model inference runs at 5 Hz and trajectory selection runs at 10 Hz. The selected trajectory is delivered to the native Autoware planning validator before the trajectory follower. The supervision layer checks message freshness, origin and tracking consistency, acceleration, curvature, and trajectory structure. It can attenuate lateral predictions or recover a bounded reference when the candidate permits it. Near traffic signals, junctions, native stop points and the goal, it can defer to the native planner. Critical faults latch and request STOP; they do not automatically resume PPO. MRM and controller feedback are monitored throughout operation.

The integration is restricted to an experimental empty-road AWSIM demo scope. These checks and STOP requests do not guarantee vehicle safety or collision avoidance.

### AWSIM demonstration results

| Planner status | Selection cycles | Share |
|---|---:|---:|
| PPO_RAW | 406 | 52.66% |
| PPO_RAW_ADAPTED | 63 | 8.17% |
| PPO_CORRECTED | 164 | 21.27% |
| PPO_CORRECTED_ADAPTED | 16 | 2.08% |
| BASELINE_CONTEXT | 122 | 15.82% |
| **Total** | **771** | **100%** |

PPO-based trajectories were selected in **84.2%** of the counted cycles, while the native planner handled the remaining **15.8%**. These figures come from the terminal counters of one successful driving demonstration. Initial baseline-only and READY cycles are excluded. No complete rosbag was retained for this run, and the figures are not an overall success rate or a safety metric.

### Integration Challenges and Troubleshooting

| Issue | Investigation and findings |
|---|---|
| Point cloud rate instability | Increased Linux UDP receive-buffer capacity and configured the CycloneDDS receive buffer. Observed obstacle-segmentation point cloud reception improved from roughly 5–6 Hz to approximately 10 Hz after the changes and restart. |
| EKF twist queue overflow | Increased the local queue capacity from 2 to 5 to accommodate measurement arrival fluctuations. |
| Intermittent EKF diagnostic warnings | Investigated the diagnostic initialization logic in the installed Autoware Core revision (`f25f83c6`). A local diagnostic workaround was tested; the EKF package reported no unit-test failures (161 tests, including 35 skipped). The equivalence of this workaround to an upstream fix and its safety implications have not been verified. |
| Stale AD API diagnostics | Changed the diagnostic publication period from 1.0 s to 0.5 s in the local simulation configuration, leaving the diagnostic timeout unchanged. Subsequent monitoring showed fewer stale-state interruptions. |
| Controller input compatibility | Investigated an interpolation exception in the control container and added checks for finite values, positive spatial increments and strictly increasing time keys. |

These are observations from the local simulation setup, not guarantees of resolution on other systems. The PPO inference frequency was not increased to match the LiDAR frequency.

## Pretrained Models and Evaluation

Both selected actor checkpoints are included. Full optimizer, critic and training-resume checkpoints are omitted.

- [High-speed PPO actor](results/highway/ppo_runs_1000/best_rl_transformer.pth)
- [Low-speed PPO actor](results/low_speed/ppo_runs_low_speed_recovery_100/best_rl_transformer.pth)

The models use different output parameterizations and must be loaded with their corresponding `model.py`.

### HighwayEnv setup

Use a dedicated Python environment for each experiment if necessary. Install the corresponding `requirements.txt` before running the scripts. The requirement files do not pin exact versions from the historical environment.

**Evaluate the high-speed checkpoint:**

```bash
cd highway
pip install -r requirements.txt
python evaluate.py --checkpoint ../results/highway/ppo_runs_1000/best_rl_transformer.pth \
    --episodes 30 --seed 50000
```

**Evaluate the low-speed checkpoint** (from the repository root):

```bash
cd low_speed
pip install -r requirements.txt
python evaluate.py --checkpoint ../results/low_speed/ppo_runs_low_speed_recovery_100/best_rl_transformer.pth \
    --episodes 5 --vehicles 0 --start-from-zero --render
```

### Train from scratch

From `highway/`:

```bash
python collect_data.py --episodes 150
python train_bc.py --epochs 40
python train_ppo.py --episodes 1000 --output-dir ppo_runs_reproduced
```

From `low_speed/`:

```bash
python collect_data.py mixed --episodes 150
python collect_data.py recovery --episodes 200
python train_bc.py --epochs 40
python train_ppo.py --episodes 100 --eval-every 20 --eval-episodes 20 \
    --eval-seed 30000 --seed 20000 --output-dir ppo_runs_reproduced
```

These are example training commands, not guarantees of reproduction of the historical results. The original datasets are not included. See the experiment configuration files for the recorded parameters.

### ROS 2 / AWSIM integration environment

The demonstration uses Ubuntu, ROS 2 Humble, Autoware, AWSIM, Lanelet2 Python bindings and a separate Python environment with PyTorch for model inference. It requires the matching Shinjuku map and a locally configured Autoware launch setup in which the planning validator receives `/planning/selected_trajectory` while the native smoother still publishes its baseline trajectory. This repository does not provide a complete Autoware installation or a turnkey launch configuration.

The inference node accepts `model_dir`, `checkpoint`, `model_python`, and `map_file` ROS parameters. Set the model directory to the repository's `low_speed/` directory and the checkpoint to the low-speed actor under `results/`. Run the planner node only in an isolated AWSIM simulation, verify its native baseline and STOP behavior before enabling PPO, and keep all native validation and MRM protections active. Do not run a baseline relay or another publisher to the selected trajectory topic alongside this planner.

## Limitations and Future Work

- Closed-loop testing is limited to selected low-speed lane-following scenarios; results are not consistently repeatable across all locations.
- Intermittent MRM activation and baseline instability were observed in some locations, including areas with bus stops or unusual lane markings. Their causal relationship to road geometry has not been established.
- The Lanelet2 observation adapter currently focuses on conventional lane geometry and is not route-aware. Complex lane layouts, lane changes and junctions require further work.
- The predicted trajectory has a short two-second horizon. Compatibility with the controller and safe behavior over a longer horizon require further evaluation.
- Localization instability, diagnostic timing and ROS 2 communication can affect closed-loop operation. Full rosbag-based evaluation remains future work.
- Traffic signal handling depends on the native planner; the learned policy does not explicitly reason about traffic light state.
- Training reproducibility and performance across multiple seeds and scenarios require additional evaluation.

The code is intended for research simulation only and is not suitable for deployment on real vehicles.

## Repository Structure

```text
highway/                 High-speed training and evaluation
low_speed/               Low-speed training and evaluation
autoware_integration/     ROS 2 inference and trajectory supervision
results/                 Selected weights, CSV logs, configurations and plots
demo/                    AWSIM demonstration video and preview
```

## Author

Muhammad Riza TF
