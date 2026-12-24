# Deep Learning RF Modulation Classifier

This project classifies the modulation type of a radio signal from its raw IQ samples. It compares three PyTorch models: a 1D CNN on IQ sequences, a 2D CNN on spectrograms, and a hybrid that fuses both. They are trained on the 24 classes of the RadioML 2018.01A dataset. The trained system was also tested on a Raspberry Pi with simulated real-time signals, not over-the-air captures.

It began as a university minor project and is now being extended as a final-year major project, with a paper planned.

## Results

| Model | Input | Test accuracy |
|:---|:---|:---:|
| 1D CNN | Raw IQ, `(2, 1024)` | 83% |
| 2D CNN | STFT spectrogram, `(1, 128, 256)` | 77% |
| **Hybrid fusion** | Both | **87%** |

**Limitation:** the models were trained and evaluated only on signals with SNR ≥ 0 dB. These results do not cover lower SNR.

## Code availability

**The full training and inference code is private while the major project is in progress. It is available on request.**

This repository contains the documentation, dataset metadata and a non-functional code outline. The results above cannot be reproduced from the public files alone.

## Repository structure

```text
├── .gitignore
├── README.md
├── data/
│   ├── class_names.json        # Names of the 24 modulation classes
│   └── norm_stats.json         # Mean and standard deviation of the I and Q channels
├── requirements.txt            # Python dependencies of the full (private) project
└── rf_classifier_skeleton.py   # Non-functional outline of the code structure
```

### About `rf_classifier_skeleton.py`

This file shows how the project is organised: classes for the three models, data preparation, training, TCP streaming and the desktop interface. The methods are placeholders that return zeros or write log messages. It contains no neural network layers, does not load data, and does not train a model or classify signals.

Running it only prints a scripted walkthrough. **The loss, accuracy, latency and confidence values it prints are hard-coded examples, not results.** The measured accuracies are in the table above.

### Private modules

These parts of the project are not in this repository:

- **Data preparation:** SNR filtering, stratified splitting and normalization statistics
- **Training:** the 1D CNN, 2D CNN and hybrid models, plus a script that runs the whole pipeline
- **ONNX export:** conversion of trained PyTorch models
- **Streaming:** a simulated SDR transmitter and a TCP receiver that runs inference
- **Desktop interface:** a Tkinter application for loading signals and viewing predictions

Trained model weights and dataset split files are not included either.

## System architecture

The diagram shows the full project. The processing, training, streaming and interface modules in it are private.

```mermaid
graph TD
    subgraph Data["Data processing (private)"]
        A["RadioML 2018.01A dataset"] --> B["SNR filtering (0 dB and above)"]
        B --> C["Z-score normalization statistics"]
        B --> D["Stratified 70/15/15 split"]
    end

    subgraph Training["Model training (private)"]
        D -->|Raw IQ sequences| F["1D CNN"]
        D -->|STFT spectrograms| G["2D CNN"]
        F -->|1D features| H["Hybrid fusion head"]
        G -->|2D features| H
        F --> I["Trained models"]
        G --> I
        H --> I
    end

    subgraph Deployment["Inference (private)"]
        I --> J["Desktop interface"]
        I --> K["ONNX export"]
        L["SDR simulator"] -->|TCP stream| M["Inference receiver"]
        I --> M
        M --> N["Console predictions"]
        J --> O["Class probability plots"]
    end

    classDef stage fill:#1a1a2e,stroke:#7c3aed,stroke-width:2px,color:#e2e8f0;
    class A,I,J,L,M stage;
```

## Model architectures

### 1D CNN

- **Input:** raw IQ sequences with shape `(2, 1024)`.
- **Structure:** 1D convolutional layers with batch normalization and max pooling. Global average pooling produces a 256-value feature vector, which goes to a fully connected classifier.
- **Purpose:** learns phase and amplitude changes directly from the time-domain signal.

### 2D CNN

- **Input:** spectrograms with shape `(1, 128, 256)`, computed from the IQ signal with SciPy's Short-Time Fourier Transform (STFT) and normalized.
- **Structure:** 2D convolutional blocks with max pooling, followed by global average pooling and a classifier.
- **Purpose:** learns how the signal's frequency content changes over time.

### Hybrid feature fusion

- **Input:** the raw IQ sequence and its spectrogram.
- **Structure:** the 256-value feature vectors from the 1D and 2D CNNs are concatenated into 512 values and passed to a multi-layer classifier.
- **Purpose:** combines time-domain and frequency-domain features.

```mermaid
graph LR
    Input["Complex IQ Signal"] --> TimeDomain["Time-Series (2, 1024)"]
    Input --> FreqDomain["Spectrogram (1, 128, 256)"]
    
    TimeDomain --> CNN1D["1D CNN Backbone"]
    FreqDomain --> CNN2D["2D CNN Backbone"]
    
    CNN1D --> Feature1D["1D Feature Vector (256)"]
    CNN2D --> Feature2D["2D Feature Vector (256)"]
    
    Feature1D & Feature2D --> Concatenate["Concatenation Layer (512)"]
    Concatenate --> DenseFusion["Multi-Layer Dense Classifier"]
    DenseFusion --> Output["24 Modulation Classes (Softmax)"]

    style Concatenate fill:#7c3aed,stroke:#fff,stroke-width:1px,color:#fff;
    style Input fill:#0f0f1a,stroke:#06b6d4,stroke-width:2px,color:#fff;
    style Output fill:#10b981,stroke:#fff,stroke-width:1px,color:#fff;
```

## Simulated real-time streaming

The private streaming modules imitate a software-defined radio (SDR) sending IQ data over TCP to a receiver such as a Raspberry Pi. No radio hardware is involved in the signal source. The simulator generates BPSK, QPSK and 16QAM signals and applies:

- Rayleigh fading
- Carrier frequency offset (CFO)
- IQ imbalance (gain offset)
- Additive white Gaussian noise (AWGN) at a chosen SNR

```mermaid
sequenceDiagram
    participant SDR as SDR simulator (client, private)
    participant Server as Inference receiver (server, private)
    
    Note over SDR: Generates synthetic signal<br/>(BPSK, QPSK, 16QAM)
    Note over SDR: Applies Rayleigh fading,<br/>CFO, IQ imbalance and AWGN
    SDR->>Server: Connects via TCP
    
    loop Real-time stream
        SDR->>Server: Sends raw IQ float32 bytes (1024 samples)
        Note over Server: Normalizes using data/norm_stats.json
        Note over Server: Runs 1D CNN inference
        Server->>Server: Prints prediction and confidence
    end
```

## Dataset

The project uses RadioML 2018.01A (`GOLD_XYZ_OSC.0001_1024.hdf5`), which contains IQ signals, one-hot labels and SNR values. The dataset is not included here.

## License and copyright

Developed as a University Minor Project. All rights reserved. Code is distributed for educational and assessment purposes.
