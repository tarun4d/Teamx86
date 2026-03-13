# AI-Powered Wireless Spectrum Intelligence System
See architecture details below.
1. Data & Simulation Layer
The foundation of the system is the Network Simulator, which models the physical environment.

Base Station Environment: Manages geographic base station nodes and their static properties (frequency band, capacity).

User Mobility Engine: Simulates real-time user movement using random-walk patterns to generate dynamic traffic loads.

Physical Layer Modeling: Calculates signal strength (RSSI), signal-to-noise ratio (SNR), and interference penalties based on the Haversine distance and path-loss models.

2. Intelligent Inference Layer (The Models)
This layer contains independent AI modules that transform raw simulator telemetry into actionable intelligence.

Demand Forecaster: A Temporal Transformer that processes a 48-hour lookback window to predict usage for the next 24 hours.

Interference CNN: A computer vision model (ResNet) that classifies spectrogram images into categories like "co-channel" or "rogue transmitter."

Source Localizer: A hybrid engine that uses weighted triangulation for a coarse estimate and Gradient Boosted Regression for high-precision GPS refinement of interference sources.

Allocation Engine: A decision-making module that utilizes Linear Programming for global optimization and a Q-learning RL Agent for adaptive, per-station band switching.

3. Application & Integration Layer
The system's operational logic is exposed through a modern web stack.

FastAPI Backend: Acts as the central orchestrator, managing requests to the AI models and running the network simulation.

Spectrum Agent: An autonomous assistant that leverages LLMs (Claude) to interpret system KPIs and generate natural language summaries and critical recommendations.

Reactive Dashboard: A high-fidelity UI built with HTML/CSS and Vanilla JS that provides a live map view, frequency utilization bars, and a real-time alert feed.
