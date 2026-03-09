# Project Eco-Twin
### Edge-Based Predictive Maintenance for Resource-Constrained Industrial Assets

![Status](https://img.shields.io/badge/Status-Active%20Development-yellow)
![Domain](https://img.shields.io/badge/Domain-Industrial%20IoT%20%7C%20TinyML-blue)
![Platform](https://img.shields.io/badge/Platform-ESP32%20%7C%20520KB%20SRAM-green)
![Role](https://img.shields.io/badge/Role-Principal%20Investigator-orange)

> *A fully edge-native industrial digital twin — all ML inference on a 520 KB SRAM microcontroller, no cloud required.*

---

## The Problem

Predictive maintenance exists as a concept across the Indian industry. The infrastructure it assumes — cloud connectivity, expensive SCADA systems, dedicated sensor arrays, and IT staff to maintain them — largely does not. The result is reactive maintenance: machines are repaired after they fail, not before. For small and medium manufacturing units, this means unplanned downtime and losses they cannot absorb.

The dominant response has been to bring cloud ML to the factory floor. Eco-Twin asks the opposite question: what if the factory floor never needed the cloud at all?

---

## Project Overview

Eco-Twin is an edge-native industrial digital twin that shifts all ML inference to a single ESP32 microcontroller with 520 KB of SRAM. It fuses vibration and electrical current sensor data locally, detects anomalies in real time, and triggers visual verification only when a fault is suspected — eliminating false positives and unnecessary bandwidth consumption.

No cloud dependency. No continuous data streaming. No expensive infrastructure.

---

## Architecture

```
┌─────────────────────────────────────────────────┐
│              ESP32 (520 KB SRAM)                │
│              Edge Inference Core                │
│                                                 │
│   ┌─────────────┐           ┌─────────────┐     │
│   │  MPU6050    │           │   ACS712    │     │
│   │  Vibration  │           │   Current   │     │
│   │  Sensing    │           │   Sensing   │     │
│   └──────┬──────┘           └──────┬──────┘     │
│          │                         │            │
│          └────────────┬────────────┘            │
│                       ▼                         │
│            ┌─────────────────────┐              │
│            │   FFT Spectral      │              │
│            │   Analysis          │              │
│            │   (Real-time)       │              │
│            └──────────┬──────────┘              │
│                       ▼                         │
│            ┌─────────────────────┐              │
│            │  Isolation Forest   │              │
│            │  Anomaly Detector   │              │
│            └──────────┬──────────┘              │
│                       │                         │
│            ┌──────────┴──────────┐              │
│            ▼                     ▼              │
│   ┌─────────────────┐   ┌─────────────────┐     │
│   │  MQTT Alert     │   │  Visual Verify  │     │
│   │  Telemetry      │   │  OV2640         │     │
│   │  (on fault)     │   │  (planned)      │     │
│   └─────────────────┘   └─────────────────┘     │
└─────────────────────────────────────────────────┘
```

### Design Decisions

**Why 520 KB SRAM as a hard constraint?**
Designing within the ESP32's native memory limit ensures the system is deployable on hardware already present in most small industrial facilities — no specialised compute, no additional cost. The constraint is not a limitation to work around; it is the research problem itself.

**Why Isolation Forest for anomaly detection?**
Isolation Forest is well-suited for edge deployment: it is unsupervised (no labelled fault data required), computationally lightweight, and interpretable. Fault signatures in industrial motors are often sparse and context-dependent — properties that align well with tree-based isolation approaches.

**Why FFT-based spectral analysis before inference?**
Raw sensor streams contain significant redundancy. Real-time FFT extracts frequency-domain harmonic features that are directly meaningful for rotating machinery fault detection — reducing data dimensionality before inference and substantially lowering MQTT bandwidth consumption.

**Why event-triggered visual verification?**
Continuous video streaming is infeasible on constrained hardware and bandwidth. By activating visual verification only on anomaly detection events, the system reduces false positives from environmental noise while keeping power and bandwidth consumption minimal.

---

## Hardware Stack

| Component | Role | Status |
|-----------|------|--------|
| ESP32 microcontroller | Edge inference core | In hand |
| MPU6050 accelerometer | Vibration sensing | In hand |
| ACS712 current sensor | Electrical current sensing | In hand |
| OV2640 camera module | Event-triggered visual verification | Planned |
| MQTT broker | Fault alert telemetry | Planned |

> **Current Status:** Core sensing hardware in hand. Implementation begins next week. Visual verification and telemetry modules are planned for a later phase.

---

## Open Research Questions

Building this system surfaces three research questions that go beyond engineering implementation:

**1. Model Pruning vs. Fault Detection Accuracy on Ultra-Constrained Hardware**
How does Isolation Forest detection accuracy degrade as model complexity increases toward the 520 KB SRAM ceiling? Is there a pruning threshold beyond which fault signatures become statistically indistinguishable from normal operation? This tradeoff has not been characterised systematically for microcontroller-class devices.

**2. Multimodal Fusion vs. Single-Sensor Baselines**
Does fusing synchronised vibration and current signatures provide statistically significant improvement in fault classification accuracy over single-sensor approaches? Or does the latency cost of synchronisation erode the advantage — particularly under the EM interference conditions common between high-current drive systems and 3.3V logic sensors?

**3. Minimum Viable Telemetry Representation**
What is the minimum telemetry representation — derived spectral features vs. raw sensor streams — that preserves fault detectability while meeting the bandwidth constraints of low-power MQTT channels in industrial environments?

These questions are the core research agenda of this project.

---

## Implementation Roadmap

- [x] System architecture design
- [x] Component selection and procurement
- [x] Research question formulation
- [ ] Sensor integration and calibration (MPU6050 + ACS712)
- [ ] FFT spectral analysis pipeline implementation
- [ ] Isolation Forest training on baseline normal operation data
- [ ] Anomaly detection pipeline integration and testing
- [ ] MQTT alert telemetry setup
- [ ] OV2640 event-triggered visual verification
- [ ] Full system integration and fault injection testing
- [ ] Paper submission — IEEE SPAC-AID 2026

---

## Research Context

Eco-Twin is part of a broader research programme in **frugal edge AI** — building intelligent systems designed from the ground up for resource-constrained real-world environments. The parallel project, [N.A.T.S.U.M.E.](https://github.com/JustFaizan/project-natsume), applies the same design philosophy to autonomous clinical robotics.

The motivating framework is **frugal innovation**: rather than asking "how do we scale down expensive systems," asking "what is the minimum viable intelligence for a given task within a given constraint environment?"

---

## Related Work

- TinyML and on-device inference for industrial IoT
- Isolation Forest for anomaly detection in resource-constrained systems
- FFT-based spectral analysis for rotating machinery fault detection
- Edge-native digital twins for Industry 5.0
- Multimodal sensor fusion under EM interference conditions

---

## Author

**Faizan Ahmed Khan**
B.Tech CSE (Data Science) | IPS Academy IES, Indore
Principal Investigator & Project Lead — Project Eco-Twin

📧 faizanahmedk09@gmail.com
🔗 [LinkedIn](https://linkedin.com/in/khanfaizanahmed)
🐙 [GitHub](https://github.com/JustFaizan)

---

## Project Status Note

This repository documents an active research and development project currently entering the implementation phase. The architecture, research questions, and hardware stack reflect the current state of the investigation. Code, experimental data, and results will be added progressively as milestones are reached.

---

*"The question is not how to bring the cloud to the factory floor. The question is how to make the factory floor not need it."*
