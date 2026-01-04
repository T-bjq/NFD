The project proposes a **cross-regional (non-line-of-sight) fire detection system** based on **Received Signal Strength (RSS)** variations collected from household wireless devices such as **Wi-Fi, BLE, and ZigBee**, enabling fire detection through walls and across floors without additional sensors or cameras.

---

## 1. Introduction

Fire incidents in high-rise residential buildings often occur at night and are difficult to detect in a timely manner due to the limitations of traditional line-of-sight (LoS) fire detectors. Existing smoke sensors and camera-based systems are restricted to specific monitored areas and cannot detect fires occurring behind walls or across floors.

To address this problem, this project proposes **CRFD**, a novel **NLoS fire detection framework** that leverages environmental disturbances in wireless signal propagation caused by **fire flames, smoke particles, and temperature changes**. By analyzing RSS fluctuations, the system can identify fire events in adjacent rooms or apartments and provide early warnings for occupants.

---

## 2. Key Features

* **Non-Line-of-Sight Fire Detection**
  Detects fire events through walls and across floors using wireless signal attenuation characteristics.

* **No Additional Hardware Required**
  Utilizes existing household wireless infrastructure (Wi-Fi / BLE / ZigBee).

* **Multi-Modal Feature Extraction**
  Combines 1D RSS time-series features and 2D RSS image representations.

* **High Detection Accuracy**
  Achieves over **95% accuracy** in real fire scenarios.

* **Privacy-Preserving**
  Does not rely on cameras or microphones.

---

## 3. System Overview

The CRFD system consists of three main stages:

1. **RSS Data Collection**
   RSS values are collected from beacon signals transmitted by household wireless devices.

2. **Data Preprocessing**
   Including RSS filtering, fluctuation detection, slicing, augmentation, and normalization.

3. **Feature Extraction and Classification**
   A dual-path deep learning architecture is adopted:

   * 1D time-series modeling using GRU
   * 2D image modeling using CNN-Transformer
     Features are fused via a self-attention mechanism for final classification.

---

## 4. Dataset Description

### 4.1 Data Collection

* **Hardware Platform**: ESP32-C6
* **Wireless Technologies**:

  * Wi-Fi (2.4 GHz)
  * BLE (iBeacon)
  * ZigBee
* **Sampling Rate**: 10 Hz
* **Environments**:

  * Adjacent rooms on the same floor
  * Corridor environments with multiple walls
  * Cross-floor residential scenarios

### 4.2 Classification Categories

The dataset includes five classes:

| Label | Description                    |
| ----- | ------------------------------ |
| SI    | Single Individual (No Fire)    |
| MI    | Multiple Individuals (No Fire) |
| WF    | Fire Only                      |
| SF    | Single Individual with Fire    |
| MF    | Multiple Individuals with Fire |

---

## 5. Data Preprocessing

The following preprocessing steps are applied:

* RSS smoothing and noise filtering
* Baseline drift compensation
* RSS fluctuation detection
* Time-series slicing
* Data augmentation (Gaussian noise, scaling, temporal shifting)
* Min–max normalization

RSS time-series segments are also converted into **2D Gramian Angular Field (GAF) images** to enhance spatial feature representation.

---

## 6. Model Architecture

The proposed NFD model adopts a **dual-path architecture**:

* **1D Path**:
  Stacked GRU layers with batch normalization for temporal feature extraction.

* **2D Path**:
  CNN layers followed by Transformer encoders for spatial and global feature modeling.

* **Feature Fusion**:
  Self-attention-based fusion is applied to integrate multimodal features before classification.

---

## 7. Experimental Results

The proposed method is evaluated using 5-fold cross-validation.
Performance comparisons with baseline models demonstrate the effectiveness of multimodal RSS feature fusion.

| Method          | Input Type  | Accuracy  |
| --------------- | ----------- | --------- |
| GRU             | 1D RSS      | 91.7%     |
| CNN             | 2D GAF      | 82.8%     |
| ResNet          | 2D GAF      | 88.3%     |
| **CRFD (Ours)** | **1D + 2D** | **95.6%** |

Experiments also show that RSS data from **BLE** achieves the best detection performance, followed by ZigBee and Wi-Fi.


