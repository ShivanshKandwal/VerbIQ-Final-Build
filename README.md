https://colab.research.google.com/drive/1PyLCIKYX7X_ef30yJepgDOajhepb2360?authuser=1#scrollTo=HnisTGHip9n7

# VerbiQ — AI-Powered Soft Skills Training & Live Interview Simulation

> **"The Leetcode for Soft Skills"** — a gamified, data-driven platform that transforms how professionals practice communication.

---

<!-- BANNER IMAGE -->
<!-- Add a full-width banner/hero screenshot of the VerbiQ homepage here -->
<!-- Suggested size: 1280×640px -->
<!-- ![VerbiQ Banner](./assets/banner.png) -->

---

## Table of Contents

- [Overview](#overview)
- [Motivation & Problem Statement](#motivation--problem-statement)
- [Core Features](#core-features)
- [System Architecture](#system-architecture)
- [Tech Stack](#tech-stack)
- [How It Works — The Algorithm](#how-it-works--the-algorithm)
- [UI Walkthrough](#ui-walkthrough)
- [ML Model Details](#ml-model-details)
- [API Integration](#api-integration)
- [Performance Results](#performance-results)
- [Future Roadmap](#future-roadmap)
- [Research Paper](#research-paper)
- [Setup & Installation](#setup--installation)
- [Team & Contributions](#team--contributions)
- [References](#references)

---

## Overview

**VerbiQ** is a full-stack, web-based AI coaching ecosystem built to quantify and gamify the development of professional soft skills. It targets the critical gap between *knowing* communication theory and *practicing* it under pressure.

Unlike passive video courses or static question banks, VerbiQ provides a live **Practice Arena** where users engage in simulated interviews, debates, and group discussions — receiving real-time, objective feedback on:

- **Tone & Emotional State** (via local TensorFlow model)
- **Fluency & Pause Patterns** (via acoustic feature extraction)
- **Semantic Alignment** (via Gemini Multimodal API)
- **Confidence & Behavioral Grades** (via a custom scoring formula)

---

## Motivation & Problem Statement

Early-career professionals face a persistent set of challenges that VerbiQ is designed to solve:

| Pain Point | What Currently Exists | VerbiQ's Solution |
|---|---|---|
| Interview Anxiety | Mock interviews with friends | 24/7 AI interviewer with configurable stress levels |
| Metric Ambiguity | "You sound nervous" — subjective feedback | Confidence Index (CI), Tone-Match Score (TMS), Pause Ratio |
| Static Learning | Articles & YouTube videos | Live Practice Arena with real-time feedback loop |
| Inaccessible Coaching | Human coaches at ₹1000+/hr | Free, on-demand AI coaching |

---

## Core Features

### 1. The Module Orbit
A gamified, orbital learning path that structures the soft skills curriculum across three main tracks:
- **Interviews** — from introductions to stress rounds
- **Group Discussions** — consensus building and argument articulation  
- **Debates** — persuasive communication and rebuttal practice

<!-- MODULE ORBIT UI SCREENSHOT -->
<!-- Screenshot of the orbital/circular module selection interface -->
<!-- ![Module Orbit](./assets/module-orbit.png) -->

---

### 2. The Practice Arena
A focused, live recording environment for mastering specific prompts (e.g., "The Perfect Introduction"). The arena captures microphone audio in real-time, processes it through the dual AI engine, and streams feedback back to the UI.

<!-- PRACTICE ARENA SCREENSHOT -->
<!-- Screenshot of the active recording session screen -->
<!-- ![Practice Arena](./assets/practice-arena.png) -->

---

### 3. The VerbiQ Bot
A sophisticated conversational AI agent that acts as the interviewer. Powered by the Gemini API, the bot:
- Generates contextually appropriate follow-up questions
- Adapts its tone based on the configured **Behavior Control** setting
- Provides instant coaching suggestions in the Conversation Log

<!-- VERBI Q BOT SIDEBAR SCREENSHOT -->
<!-- Screenshot of the bot chat window and behavior control panel -->
<!-- ![VerbiQ Bot](./assets/verbiق-bot.png) -->

---

### 4. Behavior Control Module
A unique feature that lets users configure the interviewer's personality before starting a session:

| Mode | AI Behavior |
|---|---|
| **Professional** | Formal, competency-based questions |
| **Stressful** | Rapid-fire, deliberately challenging questions |
| **Casual** | Conversational, relaxed tone |
| **Friendly** | Encouraging, supportive feedback |

---

### 5. Live Metrics Dashboard
Translates raw AI output into user-friendly visual gauges and scores:
- **Confidence Score** — percentage-based, derived from the local model's softmax probability
- **Behavioral Grade** — letter grade S through F across all analyzed metrics
- **Raw Pause Ratio** — exact percentage of silence detected in the response
- **Interview Health** — longitudinal trend line across multiple sessions

<!-- DASHBOARD / LIVE METRICS SCREENSHOT -->
<!-- Screenshot of the metrics dashboard with gauges and grades -->
<!-- ![Live Metrics Dashboard](./assets/dashboard.png) -->

---

## System Architecture

VerbiQ operates on a **Hybrid Dual-Engine Architecture** — combining local inference speed with cloud-level semantic intelligence.

```
┌─────────────────────────────────────────────────────┐
│                   USER (Browser)                    │
│    React/HTML Frontend  ←→  WebRTC Audio Capture    │
└──────────────────────┬──────────────────────────────┘
                       │ HTTP (POST /analyze)
                       ▼
┌─────────────────────────────────────────────────────┐
│              Flask Backend (Python)                 │
│                                                     │
│  ┌─────────────────────┐  ┌──────────────────────┐  │
│  │  ENGINE A: SENTINEL  │  │  ENGINE B: STRATEGIST│  │
│  │  (Local TensorFlow) │  │  (Gemini Multimodal) │  │
│  │                     │  │                      │  │
│  │  • Audio → WAV      │  │  • Semantic Validation│  │
│  │  • MFCC Extraction  │──▶  • Conflict Resolution│  │
│  │  • Emotion Inference│  │  • JSON Feedback Gen  │  │
│  │  • Pause Ratio Calc │  │  • Coaching Language  │  │
│  └─────────────────────┘  └──────────────────────┘  │
│                       │                             │
│                       ▼                             │
│              Feedback Aggregator                    │
│         (JSON payload: CI, TMS, Grade)              │
└──────────────────────┬──────────────────────────────┘
                       │
              ┌────────┴────────┐
              │   SQLite DB     │
              │ (Session History│
              │  Progress Data) │
              └─────────────────┘
```

<!-- ARCHITECTURE DIAGRAM IMAGE (optional — can replace the ASCII above) -->
<!-- A cleaner system diagram drawn in draw.io or Figma -->
<!-- ![Architecture Diagram](./assets/architecture.png) -->

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | HTML/CSS, JavaScript (ES6+), React |
| **Backend** | Python 3.10, Flask, Flask-CORS |
| **Local AI Model** | TensorFlow 2.15 / Keras (Sequential DNN) |
| **Audio Processing** | Librosa (MFCCs), Pydub, FFmpeg |
| **Cloud AI** | Google Gemini Multimodal API |
| **Database** | SQLite (session persistence) |
| **Deployment** | pyngrok (public tunnel for dev/testing) |
| **Dataset** | RAVDESS (1,440 audio files, 24 actors, 8 emotions) |

---

## How It Works — The Algorithm

Every audio chunk captured in the Practice Arena goes through a four-stage pipeline:

### Stage 1 — Pre-processing & Normalization
Raw browser audio is converted to a standardized **16-bit PCM WAV at 16kHz**. Amplitude normalization ensures consistent analysis regardless of microphone sensitivity.

### Stage 2 — Feature Extraction (The Sentinel)

**Mel-Frequency Cepstral Coefficients (MFCCs)**

The system extracts 40 MFCCs per audio frame to characterize the voice's tonal "fingerprint":

1. Audio signal is divided into short frames (20–40ms)
2. FFT converts each frame to the frequency domain
3. Mel Filter Bank maps frequencies to the human-perception scale
4. Discrete Cosine Transform produces the final coefficients

**Pause Ratio (Fluency Metric)**

$$\text{Pause Ratio} = \frac{\text{Total Duration} - \text{Active Speaking Time}}{\text{Total Duration}}$$

A threshold of `top_db=20` separates ambient noise from active speech. High pause ratio + high MFCC variance = **Communication Risk** flag.

**Python implementation:**

```python
def extract_features(wav_path):
    y, sr = librosa.load(wav_path, sr=None)
    duration = librosa.get_duration(y=y, sr=sr)
    non_silent = librosa.effects.split(y, top_db=20)
    active_time = sum([end - start for start, end in non_silent]) / sr
    pause_ratio = (duration - active_time) / duration if duration > 0 else 0
    mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    return {"mfccs": mfccs, "pause_ratio": pause_ratio}
```

### Stage 3 — Semantic Validation (The Strategist)

The 40-MFCC vector and computed pause ratio are passed to the Gemini API alongside user-set context (e.g., "Stressful Interview — Professional Tone"). Gemini performs **Conflict Resolution**:

> *Example: If the local model detects "Happy" but the user is discussing a serious project failure, Gemini flags a **Tone-Content Mismatch**.*

**Gemini Prompt Template:**

```
You are an AI Speech Coach Validator.
User Context: {context}

INPUT DATA (From Local Audio Model):
- Detected Tone: {emotion}
- Confidence: {confidence}
- Pause Ratio: {pause_ratio}

TASK:
1. VALIDATE the tone based on context.
2. GENERATE JSON with Clarity, Pacing, and Tone_Match scores.
```

### Stage 4 — Feedback Synthesis

All signals are aggregated into a structured JSON payload that drives the Live Metrics UI:

**Confidence Index (CI):**

$$CI = (w_1 \cdot P_{\text{emotion}}) + (w_2 \cdot (1 - PR))$$

Where $w_1$ weights tonal stability and $w_2$ weights speech continuity.

**Tone-Match Score (TMS):**

| Set Tone | Detected Tone | Result |
|---|---|---|
| Professional | Calm / Neutral | High TMS ✅ |
| Professional | Angry / Fearful | Low TMS → Behavioral Risk Alert ⚠️ |

---

## UI Walkthrough

### Step 1 — Select a Module
Choose your training track from the orbital interface. Modules range from beginner ("The Perfect Introduction") to advanced ("Stress Round — Technical Interview").

<!-- STEP 1 SCREENSHOT -->
<!-- ![Module Selection](./assets/step1-module-select.png) -->

### Step 2 — Configure Behavior Control
Set the interviewer's personality (Professional / Stressful / Casual / Friendly) and difficulty level from the VerbiQ Bot sidebar.

<!-- STEP 2 SCREENSHOT -->
<!-- ![Behavior Control](./assets/step2-behavior-control.png) -->

### Step 3 — Start the Session
Click **Record** in the Practice Arena. Speak your answer. The system captures audio in real-time via the browser.

<!-- STEP 3 SCREENSHOT — Recording active state -->
<!-- ![Active Session](./assets/step3-recording.png) -->

### Step 4 — Receive Live Feedback
The Conversation Log and Live Metrics panel update in real-time as the AI processes each response chunk.

<!-- STEP 4 SCREENSHOT — Feedback visible on screen -->
<!-- ![Live Feedback](./assets/step4-feedback.png) -->

### Step 5 — Review Your Interview Health
After the session, the dashboard summarizes your performance with a grade, confidence trend, and coaching notes.

<!-- STEP 5 SCREENSHOT — End-of-session summary dashboard -->
<!-- ![Interview Health](./assets/step5-summary.png) -->

---

## ML Model Details

| Property | Detail |
|---|---|
| **Dataset** | RAVDESS — 1,440 audio files, 24 professional actors |
| **Emotional Classes** | Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised |
| **Feature Vector** | 125-dimensional (40 MFCCs + spectral features + Pause Ratio) |
| **Architectures Evaluated** | Baseline DNN, Improved DNN, 1D CNN |
| **Best Model** | Baseline DNN |
| **Test Accuracy** | **81.94%** |
| **Macro AUC** | **0.9706** |
| **Loss Function** | Categorical Cross-Entropy |
| **Epochs** | 10 |
| **Model Format** | Lightweight `.keras` file for rapid server loading |

<!-- MODEL PERFORMANCE CHART -->
<!-- Add confusion matrix, ROC curve, or accuracy/loss training curve here -->
<!-- ![Model Performance](./assets/model-performance.png) -->

<!-- T-SNE / PCA VISUALIZATION -->
<!-- Optional: t-SNE or PCA cluster plot of the 8 emotional classes -->
<!-- ![Feature Clusters](./assets/tsne-clusters.png) -->

---

## API Integration

### Gemini Multimodal API
Used for semantic-level coaching that the local acoustic model cannot provide alone:
- Validates detected tone against session context
- Resolves tone-content conflicts
- Returns structured JSON with `Clarity`, `Pacing`, and `Tone_Match` scores
- Includes safety filtering to ensure professional content output

### WebRTC
Enables ultra-low latency audio capture from the browser, critical for the "live" feel of the platform.

---

## Performance Results

### Competitive Benchmark

| Feature | Toastmasters | Coursera / MOOCs | Speechling | **VerbiQ** |
|---|---|---|---|---|
| Feedback Mechanism | Peer/Subjective | None | Pronunciation only | **Objective AI Metrics** |
| Interactivity | Scheduled meetups | Passive video | Limited | **Live Practice Arena** |
| Availability | Weekly meetings | On-demand | On-demand | **24/7 On-Demand** |
| Latency | Days/weeks | None | Async | **Real-time (WebRTC)** |
| Specialization | General speaking | Theory only | Language learning | **Professional interviews** |

<!-- RESULTS TABLE / PERFORMANCE SCREENSHOT -->
<!-- Screenshot of the metrics dashboard showing a completed session result -->
<!-- ![Session Result](./assets/results-sample.png) -->

---

## Future Roadmap

### Visual Behavioral Analysis
- Webcam-based **body language tracking** (posture, gestures, eye contact)
- **Micro-expression recognition** via TensorFlow facial analysis

### Persistent Memory & Long-term Growth
- AI coach that **recalls past session weaknesses** and targets them in new simulations
- Monthly **Growth Reports** — quantified improvement in Confidence and Clarity over time

### Collaborative Features
- **AI-Driven Group Discussions** — multiple AI personas with distinct temperaments
- **Peer Comparison Benchmarking** — anonymous comparison against industry standards

### Module Expansion
- Specialized tracks: **Technical Sales**, **Crisis Communication**, **Public Debates**
- **Mobile App** using Gemini Live mode for on-the-go practice (Elevator Pitch, etc.)

---

## Research Paper

VerbiQ is formally documented in a peer-reviewed publication:

> **"Machine Learning Based Prognostic Analysis of a Hybrid Speech Emotion Recognition System Integrated with Gemini Live API: A Comprehensive Performance Assessment"**
>
> *International Journal of Scientific Research in Engineering and Management*
> Volume 10, Issue 5 — May 2026
>
> **Authors:** Shivansh Kandwal, Lavikraj Srivastav

**Key findings from the paper:**

- The **Baseline DNN** outperformed Improved DNN and 1D CNN architectures on the RAVDESS corpus
- **Test Accuracy: 81.94%**, **Macro AUC: 0.9706**
- PCA and t-SNE analysis validated the robustness of the 125-dimensional feature engineering approach
- Real-time integration of acoustic emotion detection with LLM-based semantic feedback establishes a novel coaching loop

<!-- PAPER SCREENSHOT OR DOI BADGE -->
<!-- A badge linking to the published paper or a screenshot of the abstract -->
<!-- ![Published Paper](./assets/paper-badge.png) -->

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- Node.js (if using React frontend)
- FFmpeg installed and on PATH
- A Gemini API Key from [Google AI Studio](https://aistudio.google.com/)

### 1. Clone the repository

```bash
git clone https://github.com/your-username/verbiق.git
cd verbiق
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

**`requirements.txt`:**
```
flask
flask-cors
tensorflow==2.15
librosa
pydub
pyngrok
numpy
```

### 3. Set your Gemini API key

```bash
export GEMINI_API_KEY="your_key_here"
```

### 4. Run the backend

```bash
python backend/app.py
```

The Flask server starts at `http://localhost:5000`. If using pyngrok for remote access, a public URL will be printed to the console.

### 5. Open the frontend

Open `frontend/index.html` in your browser, or serve it with any static server:

```bash
npx serve frontend/
```

### Hardware Recommendations

| Component | Minimum | Recommended |
|---|---|---|
| CPU | Quad-core, 2.5 GHz | 8-core for concurrent sessions |
| RAM | 8 GB | 16 GB |
| Microphone | Built-in | External (for clean MFCCs) |
| Network | 5 Mbps upload | 10+ Mbps for low-latency WebRTC |

---

## Team & Contributions

**Supervised by:** Mr. Dinesh Bhardwaj, Professor, Department of CSE, BPIT

**Department of Computer Science & Engineering (Data Science)**
Bhagwan Parshuram Institute of Technology, GGSIPU, Delhi — May 2026

---

### Shivansh Kandwal (35420815723) — Lead Developer & System Architect

- End-to-end dual-path system architecture design
- Complete ML pipeline: feature engineering (MFCC, spectral features, Pause Ratio), model training (DNN & CNN)
- Model evaluation: accuracy, F1-score, and AUC benchmarking
- Flask backend with pyngrok integration
- Gemini Live API integration for real-time structured coaching feedback
- Research paper authorship: methodology, experimental analysis, result visualization

### Lavikraj Srivastav (04420815723) — Validation, Research Support & System Designer

- System architecture review and design input
- Model validation and output consistency testing across training/validation/test phases
- Performance analysis: confusion matrices, ROC curves, Precision-Recall analysis
- Research manuscript review and editing for publication standards
- Iterative system feedback for technical performance and UX refinement

### Collaborative Contributions
- Conceptual ideation of VerbiQ as a real-time AI soft-skills coaching platform
- Problem formulation and research objective definition
- System integration between ML models and Gemini LLM feedback
- Multi-round testing for accuracy, usability, and responsiveness

---

## References

1. Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). *PLoS ONE, 13*(5). https://doi.org/10.1371/journal.pone.0196391

2. Google AI for Developers. (2024). *Gemini API Reference*. https://ai.google.dev/api

3. McFee, B., et al. (2015). librosa: Audio and music signal analysis in Python. *Proceedings of the 14th Python in Science Conference*. https://librosa.org/

4. Pallets Projects. (2024). *Flask Documentation (3.1.x)*. https://flask.palletsprojects.com/

5. TensorFlow. (2024). *The Sequential Model | TensorFlow Core*. https://www.tensorflow.org/guide/keras/sequential_model

6. Robert, J. (2024). *PyDub: Audio manipulation with a simple high-level interface*. http://pydub.com/

7. ngrok. (2024). *ngrok Documentation*. https://ngrok.com/docs

8. United Nations. (2015). *Sustainable Development Goals*. https://sdgs.un.org/goals

---

<p align="center">
  Built with passion at BPIT, Delhi &nbsp;|&nbsp; B.Tech CSE (Data Science) — 2026
</p>
