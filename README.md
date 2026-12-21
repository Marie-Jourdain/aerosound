# aerosound
# AeroSound — Industrial Acoustic Anomaly Detection

## Overview

AeroSound is a collaborative educational project developed during the Data Science & AI bootcamp at Le Wagon (Batch 2315, November 2026).

The project explores machine learning and deep learning approaches to classify industrial machine sounds as normal or abnormal, using acoustic recordings from the MIMII dataset.

The final modelling experiments focus on industrial fans.

## Dataset and Data Preparation

The project uses the MIMII dataset published by Hitachi, Ltd. in 2019.

The initial data preparation pipeline covers:

- 54,057 audio recordings across four machine types: fans, pumps, valves and slide rails.
- Three signal-to-noise ratios (SNR): -6 dB, 0 dB and +6 dB.
- Multichannel WAV recordings sampled at 16 kHz.
- Normal and abnormal operating conditions.

Data preparation includes metadata extraction, multichannel-to-mono conversion, acoustic feature extraction and dataset construction.

A grouped 60/20/20 train-validation-test split was prepared to mitigate data leakage. Recordings sharing the same machine type, machine ID, label and filename across different noise levels were assigned to the same partition.

## Machine Learning Approach

Three modelling approaches were explored:

- **K-Nearest Neighbors (KNN):** baseline classification using acoustic features.
- **Long Short-Term Memory (LSTM):** sequential modelling of acoustic features.
- **YAMNet:** transfer learning using pretrained audio embeddings and a classification head.

The primary evaluation metric is ROC-AUC.

## Architecture

The application combines audio preprocessing, machine learning inference and a web-based user interface.

```text
Audio recording
      |
      v
Audio preprocessing and feature extraction
      |
      v
Classification model
      |
      v
FastAPI backend
      |
      v
Streamlit frontend (AeroFront)
```

The frontend is maintained in a separate repository:
[AeroFront](https://github.com/Jana3-3/aero-front).

## Technology Stack

- **Programming:** Python
- **Data processing:** NumPy, Pandas, Librosa
- **Machine learning:** Scikit-learn, Imbalanced-learn
- **Deep learning:** TensorFlow, Keras, YAMNet
- **Backend:** FastAPI, Uvicorn
- **Frontend:** Streamlit
- **Deployment:** Docker, Google Cloud Run and Artifact Registry

## Repository Structure

```text
aerosound/
├── aerosound/
│   ├── api/          # Inference API
│   ├── ml_logic/     # Data processing and ML logic
│   ├── model/        # Modelling experiments
│   └── interface/    # Application interface logic
├── models/           # Saved models and related artefacts
├── tests/            # Unit and integration tests
├── Dockerfile
├── Makefile
├── requirements.txt
└── README.md
```

## Testing

The repository includes unit and integration tests covering:

- Audio loading and multichannel-to-mono conversion.
- Acoustic feature extraction.
- Metadata extraction.
- Dataset construction.
- Preprocessing pipeline consistency.

Some integration tests require local MIMII audio files.

## Limitations

AeroSound is an educational proof of concept and has not been validated for operational industrial use.

The application performs binary acoustic anomaly classification. It does not diagnose the causes of faults or predict future machine failures.

## Contributors

Developed as a team project during the Le Wagon Data Science & AI bootcamp.

- [Marie Jourdain](https://github.com/Marie-Jourdain)
- [Jana Seiz](https://github.com/Jana3-3)
- [Shaotong](https://github.com/Shaw202605)

## Dataset Licence and Attribution

The MIMII dataset was created by Harsh Purohit, Ryo Tanabe, Kenji Ichige, Takashi Endo, Yuki Nikaido, Kaori Suefusa and Yohei Kawaguchi (Hitachi, Ltd., 2019).

The original dataset is distributed under the Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0) licence.

Data transformations performed in this project include metadata extraction, audio preprocessing, acoustic feature extraction, subset selection, grouping and dataset partitioning.

The repository includes the following MIMII-derived data:

- `features_0dB.csv`: metadata and computed acoustic features at 0 dB.
- `aerosound/model/df_train.csv`: training metadata.
- `aerosound/model/df_validate.csv`: validation metadata.
- `aerosound/model/df_test.csv`: test metadata.

These files remain subject to the applicable terms of the
original CC BY-SA 4.0 licence.

### Scientific Reference

Purohit, H., Tanabe, R., Ichige, K., Endo, T., Nikaido, Y., Suefusa, K., & Kawaguchi, Y. (2019).
*MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection.*

Proceedings of the 4th Workshop on Detection and Classification of Acoustic Scenes and Events (DCASE 2019).

https://arxiv.org/abs/1909.09347

## Third-Party Resources

This project uses Google's pretrained YAMNet model.

- [YAMNet model](https://www.kaggle.com/models/google/yamnet) — Apache 2.0.
- [AudioSet ontology](https://research.google.com/audioset/download.html) — CC BY-SA 4.0.
- [YAMNet source repository](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet).
