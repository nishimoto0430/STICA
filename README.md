# Object‑Centric World Models for Causality-Aware Reinforcement Learning

## Abstract

World models have been developed to support sample-efficient deep reinforcement learning agents. However, it remains challenging for world models to accurately replicate environments that are high-dimensional, non-stationary, and composed of multiple objects with rich interactions since most world models learn holistic representations of all environmental components. By contrast, humans perceive the environment by decomposing it into discrete objects, facilitating efficient decision-making. Motivated by this insight, we propose Slot Transformer Imagination with CAusality-aware reinforcement learning (STICA), a unified framework in which object-centric Transformers serve as the world model and causality-aware policy and value networks. STICA represents each observation as a set of object-centric tokens, together with tokens for the agent action and the resulting reward, enabling the world model to predict token-level dynamics and interactions. The policy and value networks then estimate token-level cause--effect relations and use them in the attention layers, yielding causality-guided decision-making. Experiments on object-rich benchmarks demonstrate that STICA consistently outperforms state-of-the-art agents in both sample efficiency and final performance.

## Setup

STICA is implemented based on the Transformer-based World Model (TWM), available at <https://github.com/jrobine/twm.git>.
Install the required packages from `requirements.txt`.  Note that all experiments were conducted using **Python 3.8**.

```sh
pip install -r requirements.txt
```

Make sure you are using the following versions of core tools:

* `pip == 22.1.1`
* `wheel == 0.45.1`
* `setuptools == 62.3.0`

The Slot-based AutoEncoder of STICA relies on the repository at <https://github.com/Wuziyi616/nerv.git>.

```sh
git clone https://github.com/Wuziyi616/nerv.git
cd nerv
pip install -e .
cd ..
```

Since the Safety Gym benchmark relies on <https://github.com/openai/mujoco-py.git>, you need to install MuJoCo first.
Once that's done, you can install Safety Gym with the following command:

```sh
git clone https://github.com/openai/safety-gym.git
cd safety-gym
pip install -e .
cd ..
```

Install OCVRL benchmark with the following command:

```sh
git clone https://github.com/jsikyoon/OCRL.git
cd OCRL
pip install -e .
cd ..
```

## Training

To run STICA on a specific task, use the following command:

```sh
python -O stica/main.py --task task_name --seed seed --device device --cpu_p 1.0 --wandb disabled
```

Replace task_name with one of the available tasks listed below.

| Paper Task Name         | Command Line Task Name   |
| ----------------------- | ------------------------ |
| PointGoal1              | `Safexp-PointGoal1-v0`   |
| PointGoal2              | `Safexp-PointGoal2-v0`   |
| PointButton1            | `Safexp-PointButton1-v0` |
| PointButton2            | `Safexp-PointButton2-v0` |
| CarGoal1                | `Safexp-CarGoal1-v0`     |
| CarGoal2                | `Safexp-CarGoal2-v0`     |
| CarButton1              | `Safexp-CarButton1-v0`   |
| CarButton2              | `Safexp-CarButton2-v0`   |
| Object Goal Task        | `TargetEnv`              |
| Object Interaction Task | `PushEnv`                |
| Object Reaching Task    | `CwTargetEnv`            |

For example, to run the PointGoal1 task:

```sh
python -O stica/main.py --task Safexp-PointGoal1-v0 --seed 0 --device cuda:0 --cpu_p 1.0 --wandb disabled
```

Use --wandb online to log the metrics in weights and biases.
To use other hyperparameters, edit the file stica/config.py.

## Citation

```bibtex
@article{author2025stica,
  title={Object‑Centric World Models for Causality-Aware Reinforcement Learning},
  author={Anonymous Authors},
  journal={Submission to AAAI2026},
  year={2025},
}
```
