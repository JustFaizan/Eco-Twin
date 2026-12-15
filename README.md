# Eco-Twin — Frugal Edge-AI for Motor Anomaly Detection

[![tests](https://github.com/JustFaizan/Eco-Twin/actions/workflows/ci.yml/badge.svg)](../../actions)
[![license: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![status](https://img.shields.io/badge/TRL-2%2F3%20(simulation%20only)-orange)

Companion code for the (unpublished, under-review) research paper **"Eco-Twin: A Frugal Edge-AI Architecture for In-Situ Motor Anomaly Detection Using Spectral Analysis and Event-Triggered Optical Verification"** (F. A. Khan, A. Vashistha, H. Agrawal; IPS Academy, Indore).

> **Project Scope:** This repository contains simulation-based experiments and closed-form analysis. It does not include hardware measurements or firmware. The proposed ESP32-CAM node has been specified, budgeted and simulated, but has not yet been physically built. The results are based on synthetic vibration data rather than measurements from a real motor. The current development stage is TRL 2–3.

---

## 1. Project Overview

Eco-Twin explores a low-cost, edge-AI-based approach to detecting motor anomalies. The proposed system uses an ESP32-CAM, MPU6050 and ACS712/ADS1115 sensors to monitor motor behaviour.

For every 1.28-second data window, the system extracts six features and evaluates them using an integer-based **Isolation Forest**. To reduce false alarms, an anomaly must persist across consecutive windows before further analysis is triggered. Once an anomaly is detected, the camera is activated for event-triggered optical verification.

The approach is designed to minimise unnecessary data transmission, with only a small amount of telemetry sent from the edge node.

```mermaid
flowchart LR
  A[MPU6050 200 Hz<br/>ACS712 + ADS1115] --> B[Hann window<br/>FFT-256]
  B --> C[6 features<br/>fp fc xrms CF kappa Irms]
  C --> D[Integer Isolation Forest<br/>50 trees, Q4.12]
  D --> E{score above threshold<br/>3 consecutive windows?}
  E -- no --> F[log shock if CF high]
  E -- yes --> G[domain label + fault typing]
  G --> H[camera verification]
  H --> I[MQTT/JSON telemetry]
```

### System Diagrams

The repository includes pre-rendered diagrams (PNG files) generated from the Mermaid sources in `docs/diagrams/`.

| Signal pipeline | Firmware state machine |
|---|---|
| ![pipeline](docs/diagrams/pipeline.png) | ![fsm](docs/diagrams/firmware_fsm.png) |

| Persistence / latch / re-arm | Script-to-output mapping |
|---|---|
| ![latch](docs/diagrams/persistence_latch.png) | ![map](docs/diagrams/reproduce_map.png) |

### Research Paper Figures

The following figures illustrate the proposed system architecture, hardware interconnections and experimental analysis.

- [Figure 1: Five-tier architecture](figures/fig1_five_tier_architecture.png)
- [Figure 2: Hardware interconnect](figures/fig2_hardware_interconnect.png)
- [Figure 3: ROC and persistence](figures/fig3_roc_persistence.png)

![architecture](figures/fig1_five_tier_architecture.png)
![hardware](figures/fig2_hardware_interconnect.png)
![roc](figures/fig3_roc_persistence.png)

---

## 2. Getting Started

Follow these steps to set up the project and reproduce the experiments locally.

```bash
git clone https://github.com/JustFaizan/Eco-Twin.git && cd Eco-Twin
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test        # 17 checks, ~1 s
make reproduce   # all experiments, ~4 min on 2 CPU cores
```

All generated outputs are saved in the `results/` directory. To change the output location, set `ECOTWIN_OUT=/some/dir`.

The repository has been tested with numpy 2.5, scipy 1.18, scikit-learn 1.9, matplotlib 3.11 and pytest 9.1. The implementation uses long-established APIs.

### Repository Structure

```text
ecotwin/ecosim.py              signal generator, features, integer Isolation Forest, cycle model
experiments/benchmark.py       main benchmark: ROC, persistence, background rate, quantisation  -> final.json, roc_persist.pdf
experiments/detail_stats.py    confusion detail, Wilson intervals, z-score domain labels      -> detail.json
experiments/typing_domain_check.py  fault typing and domain-label votes                      -> typing_domain_check.json
experiments/fixed_point_check.py    Q4.12 saturation / flag-disagreement audit               (stdout)
experiments/bearing_sensitivity.py  bearing amplitude scaled 0 / -6 / -12 dB                 -> bearing_sensitivity.json
tests/                         closed-form and behavioural tests (pytest)
docs/diagrams/                 Mermaid sources and PNGs
figures/                       paper figures
results/                       outputs from a reference run of this repository
```

---

## 3. Methodology and Mathematical Model

This section describes the signal-processing pipeline, extracted features, anomaly-detection method and design calculations used in the simulation.

Sampling: $f_s = 200\,\mathrm{Hz}$, $N=256$, so $\Delta f = f_s/N = 0.78125\,\mathrm{Hz}$ and window length $T_w = N/f_s = 1.28\,\mathrm{s}$.

**Window and FFT**

$$w[n]=\tfrac12\Bigl[1-\cos\bigl(\tfrac{2\pi n}{N-1}\bigr)\Bigr],\qquad X[k]=\sum_{n=0}^{N-1}w[n]\,x[n]\,e^{-j2\pi kn/N}$$

**One-sided periodogram** (single segment, no Welch averaging)

$$\hat P[k]=\frac{2\,|X[k]|^2}{f_s\sum_{n}w^2[n]},\qquad 1\le k\le N/2-1$$

**Extracted features**

The feature vector contains six signal characteristics:

$\mathbf x=[f_p,\,f_c,\,x_{\rm rms},\,CF,\,\kappa,\,I_{\rm rms}]^T$

$$f_p=\Delta f\,\arg\max_{2\le k\le N/2-1}\hat P[k],\qquad f_c=\frac{\sum_k k\,\Delta f\,\hat P[k]}{\sum_k \hat P[k]}$$

$$x_{\rm rms}=\sqrt{\mathbb E[x^2]},\quad CF=\frac{\max|x|}{x_{\rm rms}},\quad \kappa=\frac{\mathbb E[x^4]}{(\mathbb E[x^2])^2}\ (\text{raw, Gaussian}=3),\quad I_{\rm rms}=\sqrt{\mathbb E[i^2]}$$

**Isolation Forest anomaly score** (Liu et al.)

$$s(\mathbf x,\psi)=2^{-\mathbb E[h(\mathbf x)]/c(\psi)},\qquad c(\psi)=2H(\psi-1)-\frac{2(\psi-1)}{\psi},\quad H(i)\approx\ln i+0.5772$$

With $\psi=256$: $c(256)=10.244771$ (the exact harmonic sum gives 10.248690; the approximation is what the firmware uses). The score threshold $s_{\rm th}$ is the 99th percentile of healthy validation scores. Since $2^{-u}$ is strictly decreasing, the condition $s>s_{\rm th}$ is equivalent to applying a threshold to the mean path length:

$$\mathbb E[h]<h_{\rm th}=-c(\psi)\log_2 s_{\rm th}=7.7336875 .$$

**Integer-Based Decision Rule**

The implementation uses $T=50$ trees, with path lengths stored in Q4.12 format ($L_t$ = 16-bit integers, i.e. $16\times$ the path length):

$$\sum_{t=1}^{T}L_t\;\le\;\lfloor 16\,T\,h_{\rm th}\rfloor=\lfloor 6186.95\rfloor=6186 .$$

Mixing the exact-harmonic bound (6189.32) with the approximate $c(\psi)$ produces an incorrect result. The implementation and tests therefore use the fixed value of 6186.

**Domain Labels**

For each alarm, domain labels are assigned using a majority vote across the $m=3$ flagged frames:

$$z_a=\frac{x_{\rm rms}-\mu_a}{\sigma_a},\quad z_I=\frac{I_{\rm rms}-\mu_I}{\sigma_I},\quad \theta_a=\theta_I=3$$

| Parameter | Value |
|---|---|
| $\mu_a,\ \sigma_a$ | 0.0460 g, 0.0061 g |
| $\mu_I,\ \sigma_I$ | 0.7999 A, 0.0101 A |

**Persistence and Background Alarm Rate**

If healthy frames are independently flagged with probability $p$, and the system requires $m$ consecutive flagged frames, the approximate background alarm rate is:

$$\lambda_{\rm bg}\approx\frac{3600}{T_w}\,p^{m}=2812.5\,p^{3}\ \text{h}^{-1}$$

Optical verification removes a fraction $\eta$ of the remaining alarms. The required value of $\eta$ can be calculated for a given target alarm rate.

**Shock Transient Handling**

A decaying shock should not be mistaken for a persistent motor fault. A transient of the form $A e^{-t/\tau}$, occupying a window, survives across $m$ windows only if:

$$\tau>\tau_{\min}=\frac{2T_w-t_0}{\ln(A/a_c)} .$$

**Data Bandwidth**

The following calculation compares the raw sensor-data bandwidth with the reduced edge-telemetry volume:

$$B_{\rm raw}=f_s\,n_{\rm ch}\,b_s=200\cdot4\cdot2=1600\ \text{B/s}=5.76\ \text{MB/h},\qquad B_{\rm edge}=60(140)+4(140)=8960\ \text{B/h}$$

$$1-\frac{B_{\rm edge}}{B_{\rm raw}}=99.844\,\% \quad(\text{payload only, excluding protocol overhead})$$

**Memory Requirement**

The estimated memory requirement for the Isolation Forest is:

$$50\ \text{trees}\times511\ \text{nodes}\times8\ \text{B}=204{,}400\ \text{B}=199.61\ \text{KiB}.$$

**Anti-Aliasing**

The two-pole RC ladder ($R=1.6\,\mathrm{k\Omega}$, $C=2.2\,\mu\mathrm{F}$, loaded) has a −3 dB point near 17 Hz and gives 8.5 / 15.1 / 17.7 dB at 40 / 80 / 100 Hz.

### Design and Configuration Tables

**Fixed-Point Formats**

| Format | Step | Range | Use |
|---|---|---|---|
| Q8.8 | 1/256 | ±128 | features (κ = 141 saturates at 127.996) |
| Q4.12 | 1/4096 | ±8 | path lengths / scores |

**Cycle Model (Cortex-class MCU @ 240 MHz)**

| Quantity | Value |
|---|---|
| Cycles per window | 144,048 |
| Time | 600.2 µs (791.6 µs conservative) |
| Duty cycle | 0.0469 % |
| Forest inference, conservative | 93.2 µs |

**Bus and Power**

| Item | Value |
|---|---|
| I²C, shared on GPIO 26/27, 400 kHz | 348 bit-times per 5 ms tick, 17.4 % occupancy |
| 5 V power budget | 1.60 A used of 2.0 A |

**Benchmark Configuration**

| Split | Size |
|---|---|
| Train (healthy) | 6,000 frames |
| Calibration | 4,000 frames |
| Test | 10,000 frames (400 five-frame sequences × 5 classes) |
| Forest | $T=50$, $\psi=256$, depth 8 |

---

## 4. Simulation Results

The following results are generated by running `make reproduce`.

Seeds: generator 2026, forest 7 (further seeds 99 and 555 in the sensitivity runs). Numbers below were regenerated in this repository.

| Metric | Value | Source file |
|---|---|---|
| $s_{\rm th}$ | 0.5925911 | final.json |
| $h_{\rm th}$ | 7.7336875 | final.json |
| Integer threshold | 6186 | final.json |
| Healthy frame flag rate $p$ | 0.013236 | final.json |
| Unfiltered background alarms | 37.2 h⁻¹ | final.json |
| After 3-frame persistence | 0.0033 h⁻¹ (2 events) | final.json |
| Persistent-alarm recall: unbalance / misalignment / bearing | 98.75 % / 100 % / 97.25 % | final.json |
| Bearing correctly typed | 90.5 % (362/400) | typing_domain_check.json |
| Shock frames flagged at least once | 99.67 % | final.json |
| $\eta$ needed for 0.02 h⁻¹ target (m=3) | > 0.523 | final.json |
| Rate at $\eta=0.70$ [assumed] | 0.0126 h⁻¹ | final.json |
| Float vs integer forest flag disagreements | 5 frames, agreement 99.95 % | detail.json |

### Fault-Typing Confusion Matrix

The matrix below compares the true fault categories with the predicted categories. Rows represent the true class, while columns represent the predicted class. The final column indicates unresolved predictions. Values are taken from `typing_domain_check.json`.

| true \ pred | normal | unbal. | misal. | bearing | shock | unres. |
|---|---|---|---|---|---|---|
| normal | 389 | 0 | 0 | 0 | 11 | 0 |
| unbalance | 5 | 395 | 0 | 0 | 0 | 0 |
| misalignment | 0 | 1 | 399 | 0 | 0 | 0 |
| bearing | 11 | 24 | 0 | 362 | 0 | 3 |
| shock | 40 | 0 | 0 | 0 | 360 | 0 |

### Evidence Classification

The following tags distinguish simulated results, analytical calculations, literature-based information and design assumptions.

| Tag | Meaning |
|---|---|
| **[S]** | Simulated here, reproducible from this repo |
| **[A]** | Closed-form analysis or datasheet arithmetic |
| **[L]** | Taken from the literature |
| **[T]** | Target or design assumption, not demonstrated |

### Bearing-Amplitude Sensitivity Analysis

This experiment evaluates how changes in simulated bearing impulse amplitude affect anomaly detection and fault classification. The results are generated using `experiments/bearing_sensitivity.py`.

| Scale | Change | Persistent-alarm recall | Typed as bearing |
|---|---|---|---|
| 1.0 | 0 dB | 97.3 % | 90.5 % |
| 0.5 | −6.02 dB | 65.7 % | 41.2 % |
| 0.25 | −12.04 dB | 9.3 % | 1.5 % |

These results show that detection and classification performance are highly sensitive to bearing-fault amplitude. Performance is considerably lower for weaker simulated faults.

---

## 5. Sensitivity-Run Correction

An earlier version of the sensitivity driver scaled the bearing amplitude cumulatively. As a result, the run labelled "−12 dB" actually represented approximately −18 dB and reported 0 %.

The current version scales each experiment from the fixed baseline. Therefore, the corrected results at −12 dB are **9.3 % persistent recall and 1.5 % correct typing**, as shown in the sensitivity table above.

---

## 6. Testing

Run `make test` to execute the repository's 17 checks.

The tests cover:

- $c(256)$ and the anomaly-threshold calculation.
- Hann window implementation and frequency-bin geometry.
- Aliasing of a 123.2 Hz tone to 76.8 Hz.
- Fixed-point quantisation steps.
- Cycle-count and memory calculations.
- Telemetry, I²C and power-budget calculations.
- Background alarm-rate formula.
- RC ladder attenuation.
- Feature-vector calculation for a pure tone.
- Seeded experiment reproducibility.
- Integer Isolation Forest structure.
- Equivalence between the score-based and path-length-based decision rules.

---

## 7. Limitations and Current Scope

The current work is based on simulation and analytical modelling. The following limitations should be considered when interpreting the results:

- Only synthetic data is used. Real motor behaviour, mounting resonances and load variations are not modelled.
- Firmware has not been developed. The pseudocode described in the research paper is not compiled firmware.
- Electrical-only faults are not simulated, so the corresponding "electrical" label branch remains untested.
- The optical-verification removal fraction $\eta$ is an assumed value [T], not an experimentally demonstrated result.
- Telemetry savings represent payload-volume calculations, not measured radio-energy consumption.

These limitations define the current scope of the project and identify areas for future hardware implementation and real-world validation.

---

## 8. Citation

For citation details, refer to [`CITATION.cff`](CITATION.cff). GitHub also provides a **Cite this repository** option.

```bibtex
@misc{khan2026ecotwin,
  title  = {Eco-Twin: A Frugal Edge-AI Architecture for In-Situ Motor Anomaly Detection Using Spectral Analysis and Event-Triggered Optical Verification},
  author = {Khan, Faizan Ahmed and Vashistha, Aditya and Agrawal, Hanisha},
  year   = {2026},
  note   = {Code: https://github.com/JustFaizan/Eco-Twin}
}
```

---

## 9. License

This project is distributed under the [MIT License](LICENSE).

© 2026 Faizan Ahmed Khan, Aditya Vashistha, Hanisha Agrawal.
