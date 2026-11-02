# Industrial Steel Surface Anomaly Detection

**Deep Learning & Generative AI Project — BS Data Science and Applications**

## Overview

This project focuses on automated detection and semantic segmentation of surface defects in industrial steel strips using deep learning.

The objective is to identify and localize different categories of surface anomalies using grayscale line-scan images.

## Problem Statement

Industrial steel inspection requires accurate identification of surface defects, including small scratches and larger irregular anomalies.

This project explores encoder-decoder segmentation architectures and transfer learning to improve defect localization and generalization.

## Dataset

- Image format: Grayscale
- Image dimensions: 128 × 800
- Task: Semantic segmentation
- Defect categories: defect_a, defect_b, defect_c, defect_d
- Annotation format: Run-Length Encoding (RLE)

## Methodology

The project investigates:

- Image preprocessing and mask decoding
- Exploratory data analysis
- U-Net segmentation architecture
- Training from scratch
- ImageNet-pretrained encoders
- ResNet-34 and EfficientNet-B0
- BCE, Dice and compound loss functions
- Data augmentation and model optimization
- Prediction thresholding and post-processing

## Experimental Development

The model development process involves multiple experimental iterations, with Kaggle validation/submission performance improving from approximately 0.47 to 0.67.

Detailed experiment configurations and results will be documented in the reports and experiment logs.

## Repository Structure

```text
notebooks/    Experimental and milestone notebooks
src/          Reusable implementation
configs/      Experiment configurations
reports/      Technical reports and figures
results/      Evaluation results
docs/         Project documentation
models/       Model-related utilities
```

## Experiment Tracking

Weights & Biases (W&B) is used to track training experiments and compare model performance.

## Current Status

Transfer learning and stronger segmentation architectures are under development.

## Reproducibility

Install dependencies using:

```bash
pip install -r requirements.txt
```

Dataset and competition access are managed separately through Kaggle.

## Author

**24f3001385**
aka ~**Ankush**

BS in Data Science and Applications

Deep Learning & Generative AI Project