# Drone Security Analyst Agent

An AI-powered drone security monitoring prototype that processes video footage and simulated drone telemetry, identifies visible objects, detects security-related events, generates alerts, and makes recorded observations searchable through a conversational security analyst agent.

## 1. Project Overview

The Drone Security Analyst Agent is designed for monitoring a fixed property using a docked drone. It combines video analysis, telemetry simulation, event detection, persistent storage, and an AI-assisted agent to support security monitoring.

The prototype can:

- Extract frames from video footage at configurable time intervals.
- Analyze images using a Vision-Language Model (VLM) through Ollama.
- Identify visible vehicles and people.
- Store frame descriptions, detected objects, timestamps, and locations in SQLite.
- Search indexed observations by object, location, and time.
- Detect predefined security events and generate alerts.
- Track alert status through acknowledgement and resolution.
- Answer natural-language security questions using a LangChain-based agent.
- Maintain conversational context for follow-up questions.
- Display monitoring information through a Streamlit dashboard.

**Important:** The project includes simulated telemetry and synthetic test footage. The prototype demonstrates the processing pipeline and should not be considered a fully deployed real-world security system.

### Project Architecture

![Drone Security Analyst Architecture](drone-security-architecture.png.png)

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Video processing | OpenCV |
| Vision-language analysis | Moondream through Ollama |
| Agent framework | LangChain |
| Local model runtime | Ollama |
| Database | SQLite |
| Dashboard | Streamlit |
| Automated testing | Pytest |


## 3. Project Structure

```text
drone-security-analyst/
├── app.py
├── dashboard.py
├── create_test_video.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── src/
│   ├── agent_tools.py
│   ├── alert_engine.py
│   ├── config.py
│   ├── context_manager.py
│   ├── database.py
│   ├── event_detector.py
│   ├── frame_indexer.py
│   ├── langchain_agent.py
│   ├── models.py
│   ├── security_agent.py
│   ├── simulator.py
│   ├── telemetry.py
│   ├── video_processor.py
│   └── vlm_analyzer.py
├── data/
├── docs/
└── tests/
```


## 4. Requirements

- Python 3.14 (development and testing environment; other compatible versions may work).
- Ollama installed and running locally.
- Moondream model downloaded through Ollama.
- Windows, Linux, or macOS with the required Python packages.

## 5. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/Usha-sundarapu/drone-security-analyst.git
cd drone-security-analyst
```

### Step 2: Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install and configure Ollama

Install Ollama from:

https://ollama.com/

Download the Moondream model:

```bash
ollama pull moondream
```

Verify that the model is available:

```bash
ollama list
```

Make sure the Ollama service is running before using VLM-based video analysis.

## 6. Running the Application

### Initialize the database

```bash
python app.py init
```

### Load sample data

```bash
python app.py load-sample
```

### Run the demonstration

```bash
python app.py demo
```

### View telemetry

```bash
python app.py telemetry --limit 5
```

### View indexed frames

```bash
python app.py frames
```

## 7. Video Processing and VLM Analysis

The video-processing pipeline extracts frames from an input video and analyzes selected frames using the configured VLM provider.

Example using the Moondream model:

```bash
python app.py process-video --input data/test_video.mp4 --interval 2 --location "Test Property" --provider ollama --model moondream
```

The command supports:

- `--input`: Path to the input video.
- `--interval`: Time interval between extracted frames, in seconds.
- `--location`: Location associated with the video.
- `--provider`: Select `ollama` or `mock`.
- `--model`: Select the Ollama model.

The mock provider is intended for testing the processing pipeline. Its output must not be treated as genuine AI image analysis.

### Synthetic test video

A synthetic video can be generated using:

```bash
python create_test_video.py
```

This creates a test video containing simulated vehicle and person scenes. It is useful for demonstrating the video-processing pipeline, but it is not real surveillance footage.

## 8. Searching Indexed Observations

The application supports searching recorded observations.

### Search by object

```bash
python app.py search-object "Blue Ford F150"
```

### Search by location

```bash
python app.py search-location garage
```

### Search by time

```bash
python app.py search-time --at 00:01 --minutes 5
```

### Search vehicles

```bash
python app.py vehicles
```

### Search persons

```bash
python app.py persons
```

These searches help retrieve relevant observations from the indexed frame records.

## 9. AI Security Analyst Agent

The project includes a security analyst agent that can answer questions using indexed observations and available agent tools.

Example:

```bash
python app.py ask "Where was the blue Ford F150 spotted?" --use-langchain
```

For an interactive conversation:

```bash
python app.py chat
```

Example questions:

- Where was the blue Ford F150 spotted?
- Was anyone loitering near the main gate?
- What vehicle was spotted there?

The context manager supports follow-up questions by resolving references to previously discussed objects and locations within the conversation.

## 10. Security Event Detection and Alerts

The event detection and alert system evaluates recorded observations against predefined security rules.

View detected events:

```bash
python app.py events
```

View alerts:

```bash
python app.py alerts
```

Run event detection:

```bash
python app.py detect-events
```

Acknowledge an alert:

```bash
python app.py acknowledge-alert EVT-0002
```

Resolve an alert:

```bash
python app.py resolve-alert EVT-0002
```

The alert lifecycle supports tracking alerts through their status, including new, acknowledged, and resolved states.

Example security scenarios include:

- Person loitering near the main gate.
- Person activity near the property boundary after midnight.

These scenarios are represented using simulated observations and predefined rules.

## 11. Streamlit Dashboard

The project includes a dashboard for viewing monitoring information and security alerts.

Start the dashboard:

```bash
streamlit run dashboard.py
```

Open the local URL displayed in the terminal to access the dashboard.

## 12. Testing

The project uses Pytest for automated testing.

Run the complete test suite:

```bash
python -m pytest -v
```

The latest verified test run completed with **44 passed, 0 failed, and 17 warnings**. The warnings are dependency deprecation warnings and did not affect test success.

The tests cover the implemented application components, including database operations, indexing, video-processing logic, agent functionality, and alert-related behavior.

## 13. Design Decisions

### SQLite

SQLite provides lightweight persistent storage for telemetry, video-frame metadata, detected objects, and security events. It avoids requiring a separate database server for this prototype.

### OpenCV

OpenCV is used to read video files, extract frames, resize images, and prepare images for analysis.

### Moondream and Ollama

Moondream is used as the local vision-language model for describing video frames and identifying visible objects. Ollama provides the local model runtime and API.

### LangChain

LangChain provides the agent integration and supports natural-language interaction with the application's security tools.

### Rule-based event detection

Predefined rules are used to identify specific security-related scenarios and generate explainable alerts. This keeps alert decisions separate from general image descriptions.

### Context management

The context manager maintains conversational information so the agent can interpret follow-up questions referring to previously discussed objects or locations.

## 14. Limitations and Future Improvements

Current limitations:

- The prototype uses simulated telemetry and synthetic test footage.
- Object recognition and descriptions depend on the selected VLM and image quality.
- Predefined event rules cover only selected security scenarios.
- The prototype has not been validated in a live drone deployment.

Possible future improvements:

- Integration with a live drone video and telemetry feed.
- More advanced object detection and tracking.
- Improved temporal video understanding and event summarization.
- More comprehensive security rules and anomaly detection.
- Multi-camera monitoring and scalable storage.
- Authentication, access control, and production deployment.

## 15. Responsible Use

This project is a prototype for demonstrating AI-assisted security monitoring. Model-generated descriptions and automated alerts should be reviewed before being used for real security decisions. The system should not be treated as a substitute for human supervision.

---

**Project:** Drone Security Analyst Agent  
**Purpose:** AI-assisted property security monitoring prototype  
**Core technologies:** Python, OpenCV, Moondream, Ollama, LangChain, SQLite, Streamlit, and Pytest

<<<<<<< HEAD

## AI Tools and Their Impact

AI tools were used as development assistants throughout this project.

| AI Tool | Contribution |
|---|---|
| ChatGPT | Helped with assignment understanding, project planning, troubleshooting, and documentation. |
| Claude | Provided additional AI assistance during development. |
| Cursor AI | Assisted with code writing, editing, and debugging. |
| Google Antigravity | Supported the AI-assisted coding and development workflow. |

AI tools helped accelerate development and improve problem-solving. The project implementation, integration, testing, and verification were carried out as part of the development process. AI-generated suggestions were reviewed and adapted to the project requirements.


## 15. Bonus Features

### Evidence-Based Video Summarization

The dashboard includes a video summarization feature in the Search & AI Agent section. Users can select an indexed video and generate a concise summary using its stored frame descriptions.

The summary displays:
- Number of indexed frames.
- Detected object categories.
- Associated locations.
- A summary of the indexed video descriptions.

Synthetic mock-VLM data is clearly identified in the dashboard so that test footage is not mistaken for real-world AI detections.

### Suggested Questions and Contextual Follow-Ups

The conversational analyst provides suggested security questions to help users explore common events. The context manager also supports follow-up questions by using previously discussed objects, locations, and time references.
=======
## Author

**Developed by:** Sundarapu Usha
>>>>>>> origin/main
