# Third-party material

| What | Where | License |
|---|---|---|
| three.js r170 | `src/phoenix/playground/static/vendor/` | MIT, [text](src/phoenix/playground/static/vendor/THREE_LICENSE) |
| GO2 model, MuJoCo Menagerie | downloaded by `phoenix fetch`, not in the repository | BSD-3-Clause, Unitree Robotics; the text is downloaded with it |
| Deployment constants of two public GO2 policies | `configs/sim2sim/positive_control/`, transcribed and reformatted from [rl_sar](https://github.com/fan-ziqi/rl_sar), commit `376d42c9` | Apache-2.0, Copyright (c) 2024-2025 Ziqi Fan, [text](licenses/rl_sar-Apache-2.0.txt) |
| Actuator model of Isaac Lab, rewritten in numpy | `src/phoenix/sim2sim/dc_motor.py`, from `actuator_pd.py` and `DelayBuffer`, commit `a4a7602f` | BSD-3-Clause, Copyright (c) 2022-2025 The Isaac Lab Project Developers, [text](licenses/IsaacLab-BSD-3-Clause.txt) |
| Joint and torque limits of the GO2 | `src/phoenix/sim2real/go2_model.py`, numbers from Unitree's URDF | BSD-3-Clause, Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD., [text](licenses/Unitree-BSD-3-Clause.txt) |
| Checksum of the motor commands | `src/phoenix/sim2real/motor_crc.py`, ported from `motor_crc.cpp` of [unitree_ros2](https://github.com/unitreerobotics/unitree_ros2) | BSD-3-Clause, Copyright (c) 2016-2024 HangZhou YuShu TECHNOLOGY CO.,LTD., same [text](licenses/Unitree-BSD-3-Clause.txt) |

## Policy weights

They are **not in this repository**. The terms of the simulator they were trained in neither forbid nor expressly allow
redistribution; NVIDIA was asked on 2026-12-23. They were trained in NVIDIA Isaac Sim (NVIDIA's own license) with Isaac Lab
([BSD-3-Clause](licenses/IsaacLab-BSD-3-Clause.txt), Copyright (c) 2022-2025 The Isaac Lab Project Developers) on the
Unitree GO2 robot description ([BSD-3-Clause](licenses/Unitree-BSD-3-Clause.txt), Copyright (c) 2016-2022 HangZhou
YuShu TECHNOLOGY CO.,LTD.). They were evaluated with the MuJoCo Menagerie model above. No NVIDIA software or assets are
redistributed. NVIDIA, Unitree and Google DeepMind do not endorse this project.
