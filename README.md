<!-- <div align="center"> -->
<!-- omit in toc -->
# Ophiuchus-Ab: A Versatile Generative Foundation Model for Advanced Antibody-Based Immunotherapy
<a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
<a href="https://pytorchlightning.ai/"><img alt="Lightning" src="https://img.shields.io/badge/-Lightning-792ee5?logo=pytorchlightning&logoColor=white"></a>

## Overview 🌟

This repository contains the official implementation of inference as well as the pre-trained weights for the Ophiuchus-Ab.

### Ophiuchus-Ab
> ["Ophiuchus-Ab: A Versatile Generative Foundation Model for Advanced Antibody-Based Immunotherapy." Zhu et al.](https://www.biorxiv.org/content/10.64898/2026.02.02.703197v1.full.pdf)

## Updates 📢
- ​**​[2026-02]​**​ We release [Ophiuchus-Ab](https://www.biorxiv.org/content/10.64898/2026.02.02.703197v1.full.pdf)!

## Table of Contents 📚

- [Quick Start](#quick-start)
  - [Installation](#installation)
  - [Model Checkpoints](#model-checkpoints)
- [Usage](#usage)
  - [Representation Learning](#representation-learning)
- [Acknowledgements](#acknowledgements)


# Quick Start

## Installation

```bash
# create conda virtual environment
env_name=Ophiuchus

conda create -n ${env_name} python=3.9 pip
conda activate ${env_name}

# automatically install everything else
pip install -r requirements.txt
```

## Model Checkpoints

Access pre-trained models:

| Model name                                                   | Model size      |
| ------------------------------------------------------------ | --------------- |
| [Ophiuchus-Ab](https://zenodo.org/records/18478480) | 800M parameters |

# Usage
## Representation Learning

After downloading the checkpoint, you can efficiently extract the representations for the example antibodies using the provided script:

```
python extract.py --checkpoint_path checkpoints/Ophiuchus-Ab.ckpt --use_multimer --sep_chains
```

# Acknowledgements

We express our sincere appreciation to the authors of these repositories:

- [facebook/esm](https://github.com/facebookresearch/esm/) 
- [bytedance/dplm](https://github.com/bytedance/dplm)
- [VarunUllanat/mint](https://github.com/VarunUllanat/mint)

# Citation
```
@article{zhu2026ophiuchus,
  title={Ophiuchus-Ab: A Versatile Generative Foundation Model for Advanced Antibody-Based Immunotherapy},
  author={Zhu, Yiheng and Ma, Jian and Yin, Mingze and Wu, Jialu and Tang, Lin and Zhang, Zhiyun and Li, Qiuyi and Feng, Shikun and Liu, Haiguang and Qin, Tao and others},
  journal={bioRxiv},
  pages={2026--02},
  year={2026},
  publisher={Cold Spring Harbor Laboratory}
}
```

