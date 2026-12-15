# Automatic Stream Buddy (ASB)

## Project Description

Automatic Stream Buddy (ASB) is a machine learning project that aims to facilitate stream management for Super Smash Bros. Ultimate tournaments through computer vision.

This project was developed for CSYS 5540: Advanced Machine Learning at the University of Vermont.

## Models

Three CNN architectures were evaluated:

- CustomCNN: Architecture adapted from Assignment 9.
- ResNet18: Fully fine-tuned using pretrained ImageNet weights.
- AICNN: Architecture developed with the assistance of ChatGPT and trained from scratch.

## Results

| Model | Parameters | Test Accuracy | Macro F1-score |
|---|---:|---:|---:|
| CustomCNN | 1,125,995 | 95.78% | 94.24% |
| ResNet18 | 11,182,155 | 98.82% | 98.17% |
| AICNN | 95,115 | 89.78% | 85.06% |

ResNet18 was selected for the prototype given its superior classification performance.

## Dataset

The dataset consists of 6,850 labeled images extracted from 101 recorded videos, distributed across 11 game states.

| Split | Images | Videos |
|---|---:|---:|
| Training | 4,807 | 52 |
| Validation | 1,025 | 25 |
| Testing | 1,018 | 24 |

Images originating from the same video were assigned exclusively to one split to reduce the risk of data leakage.

Dataset download: [SmashML.zip](https://drive.google.com/file/d/1hXjuosz2AlRw9wCpDDDaViM0gKL3TxRp/view?usp=share_link)

## Installation

Clone the repository:

```bash
git clone https://github.com/cmsalort/ASB.git
cd ASB
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

For GPU training, install the appropriate CUDA-compatible version of PyTorch and torchvision.

## Reproducing the Experiments

1. Download and extract the dataset.
2. Make sure the Dataset directory contains the train, val, and test folders.
3. Open Jupyter Notebook from the root of the repository.
4. Open the notebook corresponding to the desired model:
   - CustomCNN.ipynb
   - ResNet18.ipynb
   - AICNN.ipynb
5. Set RUN_TRAINING to True to train a model from scratch or fine-tune ResNet18.
6. Run Model_Evaluation.ipynb to evaluate the original trained models.

The original trained weights are provided in the checkpoints directory. Training is disabled by default in the training notebooks to avoid unnecessary retraining.

The original training histories, classification reports, confusion matrices, and inference benchmarks are available in the results directory.

## Prototype

The prototype uses ResNet18 to classify recorded gameplay footage at five frames per second. A temporal smoothing mechanism is used to reduce the impact of isolated incorrect predictions.

Place an input video named demo_input.mp4 inside the demo directory and execute:

```bash
python demo.py
```

The prototype generates an annotated video, classification predictions, and simulated automation events.

The recording and winner detection events are simulated. OBS Studio and Start.gg integration have not yet been implemented.

## Future Work

- Differentiate button-check matches from competitive matches.
- Improve win screen classification.
- Integrate OBS Studio and Start.gg.
- Automate scoreboard updates and stream scene transitions.
- Evaluate the application using actual tournament footage.

## Author

Coral M. Salort Nogueras

University of Vermont, 2026.

## AI Acknowledgment

Throughout the development of this project, ChatGPT (OpenAI) was used as an AI assistant to support the learning process, brainstorm ideas, assist with code development and debugging, and help design the AICNN architecture.

ChatGPT was also used to assist with the organization and writing of this README.

The author was responsible for the experimental decisions, dataset collection, model training, evaluation, and interpretation of the results.
