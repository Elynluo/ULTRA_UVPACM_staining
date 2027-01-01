# Multi-domain virtual staining through tissue-conditioned few-shot learning

This repository provides the code, pretrained weights, sample datasets, and example predictions for the manuscript *Scalable label-free intraoperative histology with matrix-parallel photoacoustic microscopy and few-shot virtual staining*. The model generates virtually stained hematoxylin and eosin (H&E) images from photoacoustic microscopy (PAM) images.
The image reconstruction and post-processing algorithms for ULTRA UV-PACM are provided separately on [Code Ocean](https://codeocean.com/capsule/9144981/tree).

## System requirements

The implementation is based on Python and PyTorch. The following software versions are installed in the current development environment:

| Software | Version |
| --- | --- |
| Python | 3.13.12 |
| PyTorch | 2.14.1 |
| torchvision | 0.29.1 |
| CUDA (PyTorch build) | 12.6 |
| Pillow | 13.0.0 |
| matplotlib | 3.11.2 |
| tqdm | 4.70.1 |
| tensorboard | 2.22.0 |
| pytorch-msssim | 1.0.0 |

Jupyter Notebook or JupyterLab is required to run the interactive demonstration notebook.

### Computational performance

The experiments reported in the manuscript were conducted using a single NVIDIA A100 GPU.

| Task | Approximate runtime |
| --- | --- |
| Multi-tissue base model pretraining | 20 hours |
| Few-shot fine-tuning | 30 minutes |
| Virtual staining inference | 360 image tiles per second |

Actual runtimes depend on the hardware configuration and input image dimensions. The supplied pretrained and fine-tuned checkpoints enable direct inference without retraining.


## Direct validation
Open [Virtual_staining_demo.ipynb](Virtual_staining_demo.ipynb)
from the repository root and execute the cells sequentially to:

- Compare pretrained tissue-conditioned and unconditioned models.
- Evaluate few-shot adaptation against conventional CycleGAN baselines.
- Explore tissue-specific staining styles and embedding interpolation.
- Quantify structural preservation using the multiscale structural
  similarity index (MS-SSIM).

The notebook uses the supplied model checkpoints and representative
datasets. No retraining is required.

## Data layout
 
| Path under [`Data/`](Data/) | Contents |
| --- | --- |
| `MultiTissueData/pam_images/<tissue>/` | ULTRA UV-PACM images for training the base model across multiple tissue types |
| `MultiTissueData/he_images/<tissue>/` | Unpaired H&E images from the same tissue types |
| `NewTissueData/fewshot_data/<tissue>/PAM/` | ULTRA UV-PACM images of new tissue for few-shot training |
| `NewTissueData/fewshot_data/<tissue>/HE/` | Unpaired H&E images of new tissue for few-shot training |
| `NewTissueData/test_data/<tissue>/PAM/` | Test images of intestinal and liver tissue acquired with ULTRA UV-PACM and SRUV-PAM |

The code assigns tissue indices by sorting the folder names alphabetically. Keep these folder names unchanged so that each tissue maps to the correct pretrained embedding.


## Code layout

### [`MultiTissueConditionedModel/`](MultiTissueConditionedModel/)

The base model learns to generate virtual H&E images from PAM images across multiple tissue types. A learned embedding guides staining for each tissue type. During few-shot adaptation, the model learns a new tissue embedding and fine-tunes the last two convolutional layers of each generator and discriminator.

| Script | Purpose |
| --- | --- |
| [`step1_trainBaseModel.py`](MultiTissueConditionedModel/step1_trainBaseModel.py) | Trains the base model and tissue embeddings on unpaired PAM and H&E images from multiple tissue types. |
| [`step2_test_existing_tissue.py`](MultiTissueConditionedModel/step2_test_existing_tissue.py) | Generates virtual H&E images using the learned embedding for a tissue type selected from the training set. |
| [`step3_fewshotFinetune.py`](MultiTissueConditionedModel/step3_fewshotFinetune.py) | Fine-tunes the base model on a small set of unpaired PAM and H&E images from a new tissue type. |
| [`step4_fewshotTest.py`](MultiTissueConditionedModel/step4_fewshotTest.py) | Uses the fine-tuned generator and the new tissue embedding to generate virtual H&E images from PAM test images. |
| [`step5_StyleTransfer.py`](MultiTissueConditionedModel/step5_StyleTransfer.py) | Applies tissue embeddings learned by the base model and their interpolation to produce new staining styles for each test image. |

### [`ConventionalCycleGAN/`](ConventionalCycleGAN/)

This folder contains two baselines adapted from the [original CycleGAN implementation](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix). Neither uses tissue conditioning. The mixed-tissue baseline adapts a pretrained model to a new tissue type by fine-tuning the same layers as in the conditioned model. The single-tissue baseline trains from scratch using only the few-shot images for the new tissue type.

| Script | Purpose |
| --- | --- |
| [`step1_train_mixed.py`](ConventionalCycleGAN/step1_train_mixed.py) | Trains a shared CycleGAN on unpaired PAM and H&E images from multiple tissue types. |
| [`step2_test_existing_tissue.py`](ConventionalCycleGAN/step2_test_existing_tissue.py) | Generates virtual H&E images for a tissue type used to train the mixed-tissue model. |
| [`step3_finetune_mixed.py`](ConventionalCycleGAN/step3_finetune_mixed.py) | Adapts the mixed-tissue model to a new tissue type by fine-tuning selected layers in the generators and discriminators. |
| [`step4_test_fewshot.py`](ConventionalCycleGAN/step4_test_fewshot.py) | Applies the fine-tuned mixed-tissue generator to PAM test images. |
| [`step1_train_scratch.py`](ConventionalCycleGAN/step1_train_scratch.py) | Trains a CycleGAN from scratch using a small set of images from one tissue type. |
| [`step4_test_scratch.py`](ConventionalCycleGAN/step4_test_scratch.py) | Applies the generator trained from scratch to PAM test images. |
