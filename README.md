# CA-MADDPG-V2.2: Attention-Assisted Multi-Agent Task Offloading in UAV-Assisted IoT Edge Networks

[![IEEE Xplore](https://img.shields.io/badge/IEEE-Xplore-00629B)](https://ieeexplore.ieee.org/document/11769176)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FICCWAMTIP72078.2026.11769176-blue)](https://doi.org/10.1109/ICCWAMTIP72078.2026.11769176)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13.0-EE4C2C)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-13.0-76B900)](https://developer.nvidia.com/cuda-toolkit)
[![Framework](https://img.shields.io/badge/Framework-Multi--Agent%20DRL-orange)](https://github.com/rafrio99/CA-MADDPG-V2.2)

Official implementation of **CA-MADDPG-V2.2: Attention-Assisted Multi-Agent Task Offloading in UAV-Assisted IoT Edge Networks**.

Published in **IEEE ICCWAMTIP 2026**.

**[IEEE Xplore](https://ieeexplore.ieee.org/document/11769176) | [DOI](https://doi.org/10.1109/ICCWAMTIP72078.2026.11769176) | [Citation](#citation)**

This repository contains the implementation of **CA-MADDPG-V2.2 (Context-Aware Multi-Agent Deep Deterministic Policy Gradient version 2.2)**, an attention-assisted multi-agent reinforcement learning framework for adaptive task offloading and resource allocation in UAV-assisted IoT edge networks.

CA-MADDPG-V2.2 combines contextual multi-agent representation learning, centralized training with decentralized execution, and inference-time resource safety projection. The framework jointly determines UAV selection, CPU allocation, and bandwidth allocation under dynamic resource constraints.

---

## Overview

UAV-assisted IoT edge networks require adaptive task offloading and resource allocation to address dynamic multi-agent interactions under limited computing and communication resources.

Conventional optimization approaches often depend on predefined system models, while traditional multi-agent reinforcement learning methods may struggle to capture contextual dependencies among distributed observations.

CA-MADDPG-V2.2 addresses these challenges by integrating:

- Shared joint-attention observation encoding
- Decentralized actor policies
- Centralized critic-based learning
- Joint task offloading and resource allocation
- Inference-time resource safety projection

The framework aims to balance task success, completion latency, and energy consumption through adaptive multi-agent coordination.

---

## Key Features

- Shared joint-attention encoding for contextual multi-agent representations
- Decentralized actor networks for agent-level decision-making
- A centralized critic for coordinated training
- Centralized training with decentralized execution (CTDE)
- Joint UAV selection, CPU allocation, and bandwidth allocation
- Inference-time resource safety projection
- Validation-based resource-floor selection
- Controlled three-seed training and fixed-episode evaluation
- Multi-objective performance evaluation
- Statistical comparison against conventional MADDPG

---

## Framework

The decision process consists of the following stages:

1. UAV agents observe their local task and resource states.
2. The joint-attention encoder generates contextual representations.
3. Decentralized actors produce UAV-selection and resource-allocation actions.
4. The inference-time safety projection refines the continuous resource decisions.
5. The resulting actions are executed in the environment.
6. The environment returns task success, latency, energy consumption, reward, and next-state feedback.
7. During training, the centralized critic supports coordinated policy optimization.

The overall framework can be represented as:

```text
AEC-IoT TaskNet Environment
              |
              v
      Local Observations
              |
              v
   Shared Joint-Attention Encoder
              |
              v
      Contextual Representation
              |
              v
       Decentralized Actors
              |
              v
          Joint Action
   ┌──────────┼───────────┐
   v          v           v
UAV         CPU        Bandwidth
Selection   Allocation Allocation
   └──────────┼───────────┘
              |
              v
 Inference-Time Safety Projection
              |
              v
       Environment Execution
              |
              v
 Success / Latency / Energy / Reward
```

During training, the centralized critic evaluates joint observations and actions to support multi-agent policy optimization.

---

## Mathematical Formulation

### Joint Observation

The joint observation at decision step $t$ is represented as:

$$
O_t = \{o_{1,t}, o_{2,t}, \ldots, o_{N,t}\}
$$

where $N$ denotes the number of UAV agents.

### Joint Action

Each agent generates a joint action consisting of UAV selection, CPU allocation, and bandwidth allocation:

$$
a_{i,t} = [a_{i,t}^{\mathrm{uav}}, a_{i,t}^{\mathrm{cpu}}, a_{i,t}^{\mathrm{bw}}]
$$

where:

- $a_{i,t}^{\mathrm{uav}}$: UAV-selection action
- $a_{i,t}^{\mathrm{cpu}}$: CPU-allocation action
- $a_{i,t}^{\mathrm{bw}}$: bandwidth-allocation action

### Shared Joint-Attention Encoder

The contextual representation is computed using scaled dot-product attention:

$$
Q_t = O_tW_Q
$$

$$
K_t = O_tW_K
$$

$$
V_t = O_tW_V
$$

$$
H_t = \mathrm{softmax}\left(\frac{Q_tK_t^\top}{\sqrt{d}}\right)V_t
$$

where:

- $W_Q$, $W_K$, and $W_V$ are learnable projection matrices.
- $d$ is the key dimension.
- $H_t$ is the contextual multi-agent representation.

### Multi-Objective Reward

The reward balances task success, latency, and energy consumption:

$$
r_t = \alpha_s S_t - \alpha_T T_t - \alpha_E E_t
$$

where:

- $S_t$: aggregated task-success rate
- $T_t$: aggregated completion latency
- $E_t$: aggregated energy consumption
- $\alpha_s$, $\alpha_T$, and $\alpha_E$: reward coefficients

The learning objective is:

$$
\max_{\pi} J(\pi) = \mathbb{E}\left[\sum_{t=0}^{H}\gamma^t r_t\right]
$$

where:

- $\pi$: cooperative multi-agent policy
- $\gamma$: discount factor
- $H$: decision horizon

### Resource Constraints

The computation and communication allocations are subject to available resource constraints:

$$
\sum_i f_{i,t} \leq F_{\max}
$$

$$
\sum_i B_{i,t} \leq B_{\max}
$$

where:

- $f_{i,t}$: allocated computation resource
- $B_{i,t}$: allocated bandwidth
- $F_{\max}$: available computation capacity
- $B_{\max}$: available communication capacity

### Inference-Time Resource Safety Projection

The continuous CPU and bandwidth actions are refined using:

$$
\hat{a}_{i,t}^{x} = \max(a_{i,t}^{x}, \rho), \qquad x \in \{\mathrm{cpu}, \mathrm{bw}\}
$$

where $\rho$ represents the validation-selected resource floor.

The selected resource floor for the reported experiments is:

$$
\rho = 0.98
$$

This projection applies a lower bound to the continuous resource-action components before execution.

The resource-floor operation should not be interpreted as an independent guarantee that every aggregate resource constraint is satisfied.

---

## Environment

Experiments are conducted in the **AEC-IoT TaskNet Environment**, which models:

- UAV-assisted IoT edge computing
- Multi-agent task offloading
- CPU resource allocation
- Bandwidth allocation
- Dynamic resource constraints
- Task execution latency
- Transmission and computation energy consumption

At each decision step, agents jointly determine the serving UAV and allocate computation and communication resources.

UAV trajectory optimization and time-varying channel fading are not explicitly modeled in the current formulation and are considered future research extensions.

---

## Repository Structure

```text
CA-MADDPG-V2.2/
│
├── LICENSE
├── README.md
│
└── CA-MADDPG-V2.2-GitHub/
    │
    ├── configs/          # Experiment configuration files
    ├── figures/          # Generated figures
    ├── results/          # Evaluation and statistical results
    ├── src/              # Source code
    │
    ├── .gitignore
    ├── README.md
    ├── environment.yml
    └── requirements.txt
```

### Directory Description

| Directory/File | Description |
|---|---|
| `configs/` | Experiment and model configuration files |
| `figures/` | Generated experimental visualizations |
| `results/` | Evaluation outputs and statistical results |
| `src/` | Framework and experiment implementation |
| `environment.yml` | Conda environment specification |
| `requirements.txt` | Python package dependencies |
| `README.md` | Project documentation |
| `LICENSE` | MIT software license |

---

## Compared Methods

CA-MADDPG-V2.2 is evaluated against:

| Method | Description |
|---|---|
| MADDPG | Conventional multi-agent actor–critic baseline |
| CA-MADDPG-V2 | Earlier context-aware MADDPG variant |
| Random Allocation | Uncoordinated random resource allocation |
| Latency-Oriented Heuristic | Rule-based latency-oriented optimization |
| CA-MADDPG-V2.2 | Proposed attention-assisted multi-agent framework |

Plain CA-MADDPG and CA-MADDPG-V2.1 are not included in the final controlled comparison because complete official multi-seed results were unavailable.

---

## Evaluation Metrics

The evaluation reports four primary performance metrics:

- Cumulative reward
- Task success rate (%)
- Completion latency (ms)
- Energy consumption (mJ)

Higher cumulative reward and task success are preferred, whereas lower latency and energy consumption are preferred.

The evaluation also examines:

- Resource-floor sensitivity
- Training-seed stability
- Latency–energy trade-offs
- Component-level ablation
- Statistical significance
- Effect size

---

## Experimental Protocol

| Setting | Value |
|---|---|
| Experimental environment | AEC-IoT TaskNet |
| Training seeds | 42, 43, 44 |
| Number of training seeds | 3 |
| Evaluated checkpoint | Episode 10 |
| Fixed test episodes per model | 100 |
| Decision steps per episode | 100 |
| Validation resource floors | 0.50, 0.75, 0.85, 0.90, 0.95, 0.98 |
| Validation episodes per floor | 150 |
| Selected resource floor | 0.98 |
| GPU | NVIDIA GeForce RTX 3090 |
| GPU memory | 24 GB |

The outputs of the three independently trained CA-MADDPG-V2.2 models are averaged for each fixed test episode.

The reported episode-level statistics are subsequently calculated across the 100 fixed test episodes.

The checkpoint identifier `Episode 10` refers to the selected evaluation checkpoint and should not be interpreted as the total number of training episodes.

---

# Installation and Reproduction

The following instructions describe how to prepare the repository and its experimental environment.

The shell commands assume a Linux or compatible Unix-like environment.

The pinned dependencies are based on the original experimental environment. Compatibility with other operating systems, Python versions, and GPU architectures is not guaranteed.

---

## 1. Clone the Repository

```bash
git clone https://github.com/rafrio99/CA-MADDPG-V2.2.git
cd CA-MADDPG-V2.2/CA-MADDPG-V2.2-GitHub
```

Verify the current working directory:

```bash
pwd
ls -la
```

The working directory should contain:

```text
configs/
figures/
results/
src/
environment.yml
requirements.txt
README.md
```

All subsequent installation and reproduction commands should be executed from this directory unless otherwise specified.

---

## 2. Experimental Software Environment

The supplied environment files specify the following software versions:

| Software | Version |
|---|---|
| Python | 3.11.15 |
| Conda environment | maddpg_uav |
| PyTorch | 2.13.0+cu130 |
| PyTorch CUDA build | 13.0 |
| Gymnasium | 1.3.0 |
| PettingZoo | 1.26.1 |
| NumPy | 2.4.6 |
| Pandas | 3.0.5 |
| SciPy | 1.17.1 |
| Scikit-learn | 1.9.0 |
| Matplotlib | 3.11.1 |
| TensorBoard | 2.21.0 |

The complete dependency specifications are provided in:

- [requirements.txt](CA-MADDPG-V2.2-GitHub/requirements.txt)
- [environment.yml](CA-MADDPG-V2.2-GitHub/environment.yml)

The original environment uses CUDA 13.0-enabled PyTorch.

A compatible NVIDIA driver is required for GPU execution.

---

## 3. Create and Activate a Python Environment

Choose either Option A or Option B.

### Option A: Using venv and pip

Verify that Python 3.11 is available:

```bash
python3.11 --version
```

Create an isolated Python environment:

```bash
python3.11 -m venv .venv
```

Activate the environment:

```bash
source .venv/bin/activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required dependencies using the PyTorch CUDA 13.0 package index:

```bash
python -m pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu130
```

Check the installed dependencies:

```bash
python -m pip check
```

Verify the Python version:

```bash
python --version
```

For closer reproduction of the original environment, Python 3.11.15 is preferred.

---

### Option B: Using Conda

The original Conda environment is named:

```text
maddpg_uav
```

The exported `environment.yml` may contain an absolute environment prefix from the original experimental workstation.

Create a portable copy of the environment specification without modifying the original file:

```bash
sed '/^prefix:/d' environment.yml > environment.portable.yml
```

Create the Conda environment using the portable specification and the CUDA 13.0 PyTorch package index:

```bash
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu130 \
conda env create -f environment.portable.yml
```

Activate the environment:

```bash
conda activate maddpg_uav
```

Verify the environment:

```bash
conda env list
python --version
python -m pip check
```

The portable environment file preserves the original dependency specifications while removing the workstation-specific installation prefix.

The original `environment.yml` remains unchanged.

> The complete environment export contains Linux-specific package versions. Exact environment recreation depends on package availability and platform compatibility.

---

## 4. Verify the Computational Environment

Check the Python installation:

```bash
python --version
```

Check package compatibility:

```bash
python -m pip check
```

Check the available NVIDIA GPU and driver:

```bash
nvidia-smi
```

Verify the installed PyTorch version and CUDA availability:

```bash
python - <<'PY'
import sys
import torch
import numpy
import gymnasium
import pettingzoo

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("NumPy:", numpy.__version__)
print("Gymnasium:", gymnasium.__version__)
print("PettingZoo:", pettingzoo.__version__)
print("PyTorch CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
else:
    print("WARNING: CUDA is not available.")
PY
```

### Basic CUDA Runtime Verification

If CUDA is available, run a basic GPU tensor operation:

```bash
python - <<'PY'
import torch

assert torch.cuda.is_available(), "CUDA is not available"

device = torch.device("cuda:0")

x = torch.ones(4, device=device)
y = x * 2

torch.cuda.synchronize()

print("Device:", device)
print("GPU:", torch.cuda.get_device_name(0))
print("Result:", y.cpu().tolist())
print("Basic CUDA runtime check: PASS")
PY
```

This verifies basic CUDA tensor execution only. It does not constitute an end-to-end training or evaluation test.

The original experimental hardware includes an NVIDIA GeForce RTX 3090 with 24 GB of GPU memory.

Actual GPU memory requirements depend on the selected experiment configuration and software environment.

---

## 5. Inspect the Experiment Configurations

Experiment configurations are provided in:

```text
configs/
```

List the available configuration files:

```bash
find configs -type f | sort
```

Inspect the available Python implementation files:

```bash
find src -type f -name "*.py" | sort
```

Inspect the retained experimental results:

```bash
find results -type f | sort
```

Inspect the generated figures:

```bash
find figures -type f | sort
```

Identify Python files that expose potential command-line entry points:

```bash
grep -R -n \
  --include="*.py" \
  -E 'if __name__|ArgumentParser|argparse' \
  src/
```

Use the configuration corresponding to the required method, random seed, and evaluation setting.

Preserve the original experimental settings when attempting to reproduce the published results.

---

## 6. Usage and Reproducibility

Experiment configurations are provided in `configs/`, implementation files are provided in `src/`, and the verified evaluation outputs are retained in `results/`.

For reproduction of the reported evaluation, retain the following fixed protocol:

```text
Training seeds:                42, 43, 44
Selected checkpoint:           Episode 10
Fixed test episodes:           100 per model
Decision steps per episode:    100
Validation episodes:           150 per resource floor
Selected resource floor:       0.98
```

The validation resource-floor candidates are:

```text
0.50
0.75
0.85
0.90
0.95
0.98
```

The resource-floor selection should be performed using validation episodes rather than final test performance.

The reported final inference configuration uses:

```text
Resource floor = 0.98
```

The model-specific training and evaluation entry points should be selected from the source files provided in `src/` together with their corresponding configurations.

The commands above prepare and inspect the repository.

Full training and evaluation require the appropriate experiment entry points, configurations, environment resources, and any required model checkpoints.

Exact executable training and evaluation commands should be documented after confirming the corresponding source-code interfaces.

---

## Reproduction Workflow

The experimental workflow is summarized as follows:

```text
Clone Repository
        |
        v
Prepare Python Environment
        |
        v
Install Dependencies
        |
        v
Verify Computational Environment
        |
        v
Inspect Experiment Configurations
        |
        v
Prepare AEC-IoT TaskNet Environment
        |
        v
Train Independent Models
Seeds: 42, 43, 44
        |
        v
Select Episode 10 Checkpoint
        |
        v
Resource-Floor Validation
150 Episodes per Floor
        |
        v
Select Resource Floor = 0.98
        |
        v
Fixed Test Evaluation
100 Episodes × 100 Decision Steps
        |
        v
Aggregate Three-Seed Results
        |
        v
Statistical Analysis
        |
        v
Performance Comparison
```

---

## Verified Results

The following aggregate results were obtained under the controlled evaluation protocol.

Higher reward and success are better, whereas lower latency and energy are better.

### Overall Performance Comparison

| Method | Reward ↑ | Success (%) ↑ | Latency (ms) ↓ | Energy (mJ) ↓ |
|---|---:|---:|---:|---:|
| Latency-Oriented Heuristic | **-206.42** | **50.83** | **1613.16** | 37113.17 |
| **CA-MADDPG-V2.2** | -216.41 | 49.36 | 1684.14 | 38666.15 |
| MADDPG | -224.22 | 48.43 | 1785.91 | 43354.07 |
| CA-MADDPG-V2 | -244.67 | 45.72 | 1925.81 | **29940.52** |
| Random Allocation | -268.10 | 38.49 | 2601.07 | 86513.63 |

These values correspond to Table 2 of the published IEEE paper.

---

## Performance Improvements

Compared with conventional MADDPG, CA-MADDPG-V2.2 achieves:

| Metric | MADDPG | CA-MADDPG-V2.2 | Improvement |
|---|---:|---:|---:|
| Cumulative reward | -224.22 | -216.41 | +7.81 |
| Task success rate (%) | 48.43 | 49.36 | +0.93 percentage points |
| Completion latency (ms) | 1785.91 | 1684.14 | -101.77 ms |
| Energy consumption (mJ) | 43354.07 | 38666.15 | -4687.92 mJ |

The corresponding relative improvements are:

- **Task success rate:** 1.92% relative improvement
- **Completion latency:** 5.70% reduction
- **Energy consumption:** 10.81% reduction

Compared with Random Allocation, CA-MADDPG-V2.2 achieves:

- Higher cumulative reward
- Higher task-success rate
- Lower completion latency
- Lower energy consumption

The proposed framework provides improved learning-based resource coordination compared with conventional MADDPG and uncoordinated random allocation under the evaluated conditions.

---

## Resource-Floor Sensitivity

The inference-time resource floor is selected through validation experiments.

Six resource-floor configurations are evaluated:

| Candidate | Resource Floor |
|---|---:|
| 1 | 0.50 |
| 2 | 0.75 |
| 3 | 0.85 |
| 4 | 0.90 |
| 5 | 0.95 |
| 6 | **0.98** |

Each resource-floor configuration is evaluated using 150 validation episodes.

The resource floor of 0.98 achieves the highest observed validation success rate of 49.41% among the evaluated settings.

The selected configuration is therefore:

$$
\rho = 0.98
$$

This value is selected using validation performance before final test evaluation.

---

## Training-Seed Stability

CA-MADDPG-V2.2 is trained using three independent random seeds.

| Training Seed | Task Success Rate (%) |
|---|---:|
| 42 | 49.34 |
| 43 | 49.74 |
| 44 | 49.00 |
| **Mean** | **49.36** |
| **Standard Deviation** | **0.37** |

The reported seed-level success rate is:

$$
49.36 \pm 0.37\%
$$

These results indicate relatively consistent success rates across the three evaluated training seeds.

The seed-level standard deviation should not be confused with the episode-level sample variation used in the main statistical evaluation.

---

## Component-Level Ablation

The component-level ablation evaluates the influence of the shared joint-attention encoder and inference-time resource safety projection.

| Configuration | Success (%) ↑ | Latency (ms) ↓ | Energy (mJ) ↓ |
|---|---:|---:|---:|
| Full CA-MADDPG-V2.2 | 20.80 | 5122.10 | 80011.50 |
| Without Joint-Attention Encoder | 50.20 | 1660.61 | 37766.47 |
| Without Safety Projection | 50.40 | 1654.73 | 37452.15 |

These values correspond to Table 3 of the published IEEE paper.

The ablation experiments follow a separate experimental setting from the main performance comparison.

Under this particular ablation setting, removing either component produced better measured success, latency, and energy results than the full configuration.

Therefore, these ablation results should not be interpreted as evidence that every proposed component independently improves all performance metrics.

Further controlled component-level experiments are required to establish the individual contributions and interactions of the attention encoder and resource projection.

---

## Statistical Analysis

Statistical comparison between CA-MADDPG-V2.2 and conventional MADDPG is conducted using:

- Paired t-test
- Wilcoxon signed-rank test
- Cohen's dz effect size

The reported statistical results are:

| Statistical Test | Reported Result |
|---|---:|
| Paired t-test p-value | 6.86 × 10⁻²⁵ |
| Wilcoxon signed-rank p-value | 8.19 × 10⁻¹⁶ |
| Cohen's dz | 1.38 |

These results indicate a statistically significant difference in the reported comparison with conventional MADDPG, with a large measured effect size.

The statistical analysis uses the verified experimental package.

Statistical comparisons against other methods are not reported because their complete episode-level raw outputs were unavailable.

---

## Latency–Energy Trade-off

CA-MADDPG-V2.2 improves upon conventional MADDPG and Random Allocation across the four reported primary metrics.

However, it is not the best method for every individual metric:

- The latency-oriented heuristic achieves higher reward and task success, lower latency, and lower energy than CA-MADDPG-V2.2.
- CA-MADDPG-V2 records the lowest energy consumption among the evaluated methods.
- CA-MADDPG-V2.2 improves task success, latency, and energy consumption relative to conventional MADDPG.

The contribution of CA-MADDPG-V2.2 should therefore be interpreted as an adaptive learning-based approach for balanced multi-objective decision-making rather than universal superiority over every comparator.

---

## Hardware and Software

### Hardware

The experimental computational hardware includes:

```text
GPU:          NVIDIA GeForce RTX 3090
GPU Memory:   24 GB
```

### Software

The original environment specification includes:

```text
Conda Environment:  maddpg_uav
Python:             3.11.15
PyTorch:            2.13.0+cu130
CUDA Build:         13.0
Gymnasium:          1.3.0
PettingZoo:         1.26.1
NumPy:              2.4.6
Pandas:             3.0.5
SciPy:              1.17.1
Scikit-learn:       1.9.0
```

The required software dependencies are provided in:

```text
CA-MADDPG-V2.2-GitHub/environment.yml
CA-MADDPG-V2.2-GitHub/requirements.txt
```

Users should preserve the supplied experimental environment and dependency versions where possible when reproducing the reported results.

A compatible NVIDIA driver is required for CUDA execution.

The CUDA version associated with the PyTorch build is not necessarily the version of a separately installed system-wide CUDA toolkit.

---

## Reproducibility Resources

The repository contains resources supporting experimental reproduction and result inspection:

- Experiment configuration files
- Framework implementation
- Evaluation outputs
- Statistical analysis results
- Generated experimental figures
- Python dependency specification
- Conda environment specification
- Experimental documentation

The primary experimental settings should remain unchanged when attempting to reproduce the published results.

Exact numerical reproduction may depend on the availability of the original checkpoints, environment resources, dependency versions, and computational conditions.

---

## Limitations

The current research has several limitations:

- The reported findings are specific to the AEC-IoT TaskNet environment and the controlled evaluation protocol.
- Evaluation uses three independent training seeds.
- The final evaluation uses 100 fixed test episodes per model.
- The latency-oriented heuristic remains stronger on its specialized objective.
- CA-MADDPG-V2 achieves lower energy consumption than the proposed method.
- Component-level ablation is conducted under a separate experimental setting.
- The reported ablation results do not establish that every proposed component independently improves performance.
- Complete episode-level outputs are unavailable for some comparison methods.
- UAV trajectory optimization is not explicitly modeled.
- Time-varying channel fading is not explicitly modeled.
- Broader environmental generalization remains to be evaluated.

The reported results should not be interpreted as evidence of universal superiority or state-of-the-art performance across different environments and experimental settings.

---

## Future Work

Potential research extensions include:

- Evaluation in broader UAV-assisted edge environments
- Enhanced cooperation among UAV agents
- Joint UAV trajectory and resource optimization
- Time-varying wireless channel modeling
- Additional controlled component-level ablation
- Improved attention-based multi-agent coordination
- Generalization across dynamic network conditions
- Broader multi-seed statistical evaluation

---

## Paper

**CA-MADDPG-V2.2: Attention-Assisted Multi-Agent Task Offloading in UAV-Assisted IoT Edge Networks**

### Authors

- Masud Jabir
- Yeasin Arafat (Corresponding Author)
- Chaimae Lahlali
- Kavya Kabi Tamrakar
- Siddhartha Kumar Das
- Muhammad Zamir

### Affiliations

**School of Computer Science and Engineering**

University of Electronic Science and Technology of China (UESTC), Chengdu, Sichuan, China.

**School of Information and Software Engineering**

University of Electronic Science and Technology of China (UESTC), Chengdu, Sichuan, China.

### Publication Information

| Item | Details |
|---|---|
| Publisher | IEEE |
| Publication type | Peer-reviewed conference paper |
| Publication status | Published |
| Publication year | 2026 |
| Conference | 2026 23rd International Computer Conference on Wavelet Active Media Technology and Information Processing (ICCWAMTIP) |
| Corresponding author | Yeasin Arafat |
| IEEE document ID | 11769176 |
| DOI | 10.1109/ICCWAMTIP72078.2026.11769176 |

**Published Paper:**  
https://ieeexplore.ieee.org/document/11769176

**DOI:**  
https://doi.org/10.1109/ICCWAMTIP72078.2026.11769176

The published work presents an attention-assisted multi-agent reinforcement learning framework that integrates contextual observation encoding, decentralized actor policies, centralized critic-based learning, and inference-time resource projection for adaptive task offloading and resource allocation in UAV-assisted IoT edge networks.

---

## Research Keywords

- Multi-Agent Reinforcement Learning (MARL)
- Deep Reinforcement Learning (DRL)
- Artificial Intelligence (AI)
- Multi-Agent Deep Deterministic Policy Gradient (MADDPG)
- UAV-Assisted Edge Computing
- Internet of Things (IoT)
- Mobile Edge Computing (MEC)
- Task Offloading
- Resource Allocation
- Joint-Attention Mechanism
- Multi-Objective Optimization
- Centralized Training with Decentralized Execution (CTDE)
- Energy-Efficient Computing

---

## Citation

If you find this work useful in your research, please cite our published IEEE paper:

```bibtex
@inproceedings{ca_maddpg_v22_2026,
  title     = {{CA-MADDPG-V2.2}: Attention-Assisted Multi-Agent Task Offloading in {UAV}-Assisted {IoT} Edge Networks},
  author    = {Masud Jabir and Yeasin Arafat and Chaimae Lahlali and Kavya Kabi Tamrakar and Siddhartha Kumar Das and Muhammad Zamir},
  booktitle = {2026 23rd International Computer Conference on Wavelet Active Media Technology and Information Processing (ICCWAMTIP)},
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/ICCWAMTIP72078.2026.11769176},
  url       = {https://ieeexplore.ieee.org/document/11769176}
}
```

---

## License

This project is licensed under the **MIT License**.

See the [LICENSE](LICENSE) file for details.

The software license applies to the repository code. The published IEEE paper and external resources remain subject to their respective copyright and licensing conditions.

---

## Contact

For questions, reproducibility issues, or bug reports, please open an issue in this GitHub repository.

**Corresponding Author:** Yeasin Arafat

**Affiliation:** School of Computer Science and Engineering, University of Electronic Science and Technology of China (UESTC).

**Academic Email:** yeasinarafat@std.uestc.edu.cn

**Personal Email:** rafrio99@gmail.com

**GitHub:** https://github.com/rafrio99

**Project Repository:** https://github.com/rafrio99/CA-MADDPG-V2.2

**Published Paper:** https://ieeexplore.ieee.org/document/11769176
