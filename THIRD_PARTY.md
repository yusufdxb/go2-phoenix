# Third-party material

| What | Where | License |
|---|---|---|
| three.js r170 | `src/phoenix/playground/static/vendor/` | MIT, [text](src/phoenix/playground/static/vendor/THREE_LICENSE) |
| GO2 model, MuJoCo Menagerie | downloaded by `phoenix fetch`, not in the repository | BSD-3-Clause, Unitree Robotics; the text is downloaded with it |
| Deployment constants of two public GO2 policies | `configs/sim2sim/positive_control/`, transcribed and reformatted from [rl_sar](https://github.com/fan-ziqi/rl_sar), commit `376d42c9` | Apache-2.0, Copyright (c) 2024-2025 Ziqi Fan, [text](licenses/rl_sar-Apache-2.0.txt) |
| Actuator model of Isaac Lab, rewritten in numpy | `src/phoenix/sim2sim/dc_motor.py`, from `actuator_pd.py` and `DelayBuffer`, commit `a4a7602f` | BSD-3-Clause, Copyright (c) 2022-2025 The Isaac Lab Project Developers, [text](licenses/IsaacLab-BSD-3-Clause.txt) |
| Joint and torque limits of the GO2 | `src/phoenix/sim2real/go2_model.py`, numbers from Unitree's URDF | BSD-3-Clause, Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD., [text](licenses/Unitree-BSD-3-Clause.txt) |
| Checksum of the motor commands | `src/phoenix/sim2real/motor_crc.py`, ported from `motor_crc.cpp` of [unitree_ros2](https://github.com/unitreerobotics/unitree_ros2) | BSD-3-Clause, Copyright (c) 2016-2024 HangZhou YuShu TECHNOLOGY CO.,LTD., same [text](licenses/Unitree-BSD-3-Clause.txt) |
| Masses, inertias and joint limits of the GO2 (numbers only, no USD or mesh) | `src/phoenix/sim2sim/isaac_reference.py`, read from the `go2.usd` that Isaac Lab loads | BSD-3-Clause, Unitree Robotics, [text](licenses/Unitree-BSD-3-Clause.txt) |
| Motor model with command delay | `src/phoenix/sim_env/delayed_dc_motor.py`, adapted from `DelayedPDActuator` in Isaac Lab's `actuator_pd.py`, commit `a4a7602f` | BSD-3-Clause, Copyright (c) 2022-2025 The Isaac Lab Project Developers, [text](licenses/IsaacLab-BSD-3-Clause.txt) |
| Parts of the training tasks that follow Isaac Lab's velocity task: configuration of commands, terrain and events, and some reward and termination terms | `src/phoenix/velocity/env_cfg.py`, `mdp.py` and `isaac_terms.py`, `src/phoenix/mark/env_cfg.py`, `src/phoenix/sim_env/go2_env_cfg.py`; a printed configuration in `tests/velocity_golden/` | same license and [text](licenses/IsaacLab-BSD-3-Clause.txt) |
| Two observation scales, a curriculum rule, motor armature and a joint map (numbers and method, no code) | `src/phoenix/velocity/contract.py` and `spec.py`, `src/phoenix/sim2sim/model.py` and `joint_audit.py`, from [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) and [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) | Apache-2.0, Unitree Robotics |
| Idea of a foot clearance reward (method, no code) | `src/phoenix/velocity/mdp.py`, after [walk-these-ways](https://github.com/Improbable-AI/walk-these-ways) | MIT, Copyright (c) 2022 MIT Improbable AI Lab |
| Picture of the GO2 | `docs/figures/playground.png`, rendered from the MuJoCo Menagerie model above | BSD-3-Clause, Unitree Robotics, [text](licenses/Unitree-BSD-3-Clause.txt) |

Isaac Sim, Isaac Lab, rsl_rl, PyTorch, MuJoCo and the Python packages in `requirements.lock` are not in this repository. Whoever
installs them accepts their licenses.

## Policy weights

The seven released policies are under the [MIT license](LICENSE), like the code. They are release assets, not files of this
repository.

- **Trained here.** By the training records and the archived checkpoints, every one goes back to a single randomly initialized
  network, and no pretrained weights, motion data or policies of others were used. One intermediate checkpoint of the MARK policies,
  `mark_s42_r6`, is missing, so that step is inferred ([what was checked and what is inferred](policies/lineage.json)).
- **Contents.** The ONNX files hold the layers of the network. The PyTorch checkpoints also hold the critic and the state of
  the optimizer. There is no mesh, robot model, simulator file or code in them.
- **Trained with** NVIDIA Isaac Sim (NVIDIA's own license) and Isaac Lab ([BSD-3-Clause](licenses/IsaacLab-BSD-3-Clause.txt)) on
  the Unitree GO2 robot description ([BSD-3-Clause](licenses/Unitree-BSD-3-Clause.txt), Copyright (c) 2016-2022 HangZhou YuShu
  TECHNOLOGY CO.,LTD.), and evaluated with the MuJoCo Menagerie model above. None of these is redistributed with the weights.

NVIDIA, Unitree and Google DeepMind do not endorse this project, and have neither certified it nor approved it for use on a robot.
