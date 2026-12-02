# Drone Security Analyst Agent – System Architecture

## 1. Project Overview

The Drone Security Analyst Agent is an AI-assisted security monitoring prototype designed for a drone docked at a fixed property.

The system processes video footage and simulated drone telemetry to identify visible objects, maintain a searchable history of observations, detect predefined security events, and generate alerts. It also provides a conversational security analyst agent that can answer questions about recorded observations.

The architecture combines computer vision, a vision-language model, database indexing, rule-based event detection, conversational AI, and a monitoring dashboard.

The prototype uses synthetic test footage and simulated telemetry for demonstration and testing. It is not yet connected to a live drone deployment.

## 2. Technology and Components

| Layer | Technology | Responsibility |
|---|---|---|
| Programming | Python | Application logic and integration |
| Video processing | OpenCV | Video reading and frame extraction |
| Visual analysis | Moondream through Ollama | Image descriptions and object identification |
| Data storage | SQLite | Persistent storage of observations and events |
| Frame indexing | Python | Searching observations by object, location, and time |
| Event detection | Python rule-based logic | Identifying predefined security scenarios |
| Alert management | Python alert engine | Creating and managing security alerts |
| AI agent | LangChain | Natural-language security analysis |
| Context management | Python | Maintaining relevant conversation context |
| Dashboard | Streamlit | Displaying monitoring information |
| Testing | Pytest | Automated application testing |

## 3. High-Level System Architecture

The system is divided into the following major layers:

1. Input layer
2. Video processing and visual analysis layer
3. Telemetry and frame indexing layer
4. Database and storage layer
5. Security event detection and alert layer
6. AI agent and context management layer
7. User interface layer

### Architecture Diagram

```mermaid
flowchart TD
    A["Video Input"] --> B["OpenCV Video Processor"]
    B --> C["Frame Extraction"]
    C --> D["VLM Analyzer - Moondream"]
    D --> E["Frame Descriptions and Object Results"]

    T["Simulated Drone Telemetry"] --> F["Telemetry and Frame Indexing"]
    E --> F

    F --> G[("SQLite Database")]
    G --> H["Frame Search and Retrieval"]

    G --> I["Security Event Detector"]
    I --> J["Alert Engine"]
    J --> K["Alert Status Management"]

    H --> L["Agent Tools"]
    L --> M["Context Manager"]
    M --> N["LangChain Security Analyst Agent"]

    G --> O["Streamlit Dashboard"]
    K --> O
    N --> O
```

The diagram represents the logical application architecture. The video and telemetry inputs are processed and associated with stored observations. The database supports searching, event analysis, and dashboard presentation. The agent uses application tools and context management to answer security questions.

## 4. Input Layer

The prototype accepts video files as input and uses simulated drone telemetry.

### Video Input

Video footage is supplied to the application through the video-processing command.

The input video is read using OpenCV. Selected frames are extracted at configurable time intervals.

### Telemetry Input

The telemetry simulator provides sample drone readings associated with the fictional property.

Telemetry records provide contextual information for observations, such as timestamps and monitoring locations.

The current prototype uses simulated telemetry rather than a live drone telemetry connection.

## 5. Video Processing and VLM Analysis

The video-processing pipeline is implemented through:

- `src/video_processor.py`
- `src/vlm_analyzer.py`

### Video Processing

OpenCV is used to:

1. Open the input video.
2. Read video metadata such as frame rate and duration.
3. Extract frames at the configured interval.
4. Save extracted frames for analysis.
5. Associate extracted frames with timestamps and location information.

### Vision-Language Model

The VLM analyzer uses Moondream through the local Ollama runtime.

The analyzer receives an extracted image and generates a textual description of its visible content. The application parses the model response to obtain a description and detected-object information.

The project focuses on identifying visible vehicles and people.

Model-generated descriptions and object results are stored with the corresponding frame records.

The system should preserve the distinction between actual model-generated analysis and simulated sample descriptions.

## 6. Telemetry and Frame Indexing

The telemetry and indexing functionality connects visual observations with their associated monitoring context.

The frame indexer supports retrieval using:

- Object name
- Monitoring location
- Timestamp
- Time range
- Vehicle category
- Person category

This allows a user to retrieve relevant observations without manually examining every extracted frame.

The application uses timestamps to organize observations chronologically and support searches across the monitoring history.

## 7. Database and Storage Layer

The project uses SQLite for persistent storage.

The database implementation is located in:

`src/database.py`

The database stores application information such as:

- Telemetry records
- Extracted frame metadata
- Frame descriptions
- Detected objects
- Security events
- Security alerts

SQLite was selected because it is lightweight, requires no separate database server, and is suitable for this prototype.

The database also supports repeatable sample-data loading and structured searches.

## 8. Security Event Detection

The event detection functionality is implemented through:

`src/event_detector.py`

The system evaluates available observations against predefined security conditions.

Example security scenarios include:

- A person loitering near the main gate.
- A person walking near the property boundary after midnight.

The event detection logic is rule-based. It uses recorded observations and contextual information to identify supported security scenarios.

This separation allows visual descriptions and security decisions to be handled by different components.

A model description alone should not automatically be treated as proof of suspicious activity.

## 9. Alert Management

The alert engine is implemented through:

`src/alert_engine.py`

When a supported security event is identified, the alert system creates an alert containing relevant information.

Alert information includes:

- Event type
- Severity
- Timestamp
- Monitoring location
- Related frame
- Alert description
- Alert status

The alert lifecycle supports the following states:

1. NEW
2. ACKNOWLEDGED
3. RESOLVED

This allows an operator to review an alert, acknowledge it, and mark it resolved.

## 10. AI Security Analyst Agent

The agent functionality is implemented through:

- `src/security_agent.py`
- `src/langchain_agent.py`
- `src/agent_tools.py`

The LangChain integration allows users to ask natural-language questions about recorded security observations.

Example questions:

- Where was the blue Ford F150 spotted?
- Was anyone loitering near the main gate?
- What vehicle was spotted there?

The agent uses application tools to retrieve relevant information from the indexed records.

The purpose of the agent is to provide answers grounded in the application's stored observations rather than inventing events or locations.

## 11. Context Management

The context management functionality is implemented in:

`src/context_manager.py`

The context manager maintains relevant information from the current conversation.

In the current implementation, context resolution is used by the dashboard's deterministic SecurityAnalystAgent to interpret follow-up questions that refer to previously discussed objects or locations.

For example:

**Question 1:** Where was the blue Ford F150 spotted?

**Question 2:** What vehicle was spotted there?

The second question can use the previously established location and vehicle information to retrieve the relevant observation.

The LangChain agent provides a separate natural-language interface and is not currently integrated with this context manager.

The context manager is implemented in Python rather than relying on a separate hosted memory service.
## 12. Dashboard and User Interface

The dashboard is implemented in:

`dashboard.py`

Streamlit provides a user interface for monitoring information.

The dashboard brings together information from the application's storage and monitoring components.

It supports viewing relevant monitoring information, including recorded observations and security alerts.

Start the dashboard using:

```bash
streamlit run dashboard.py
```

## 13. End-to-End Data Flow

The overall processing sequence is:

1. The application receives a video file.
2. OpenCV extracts frames at the selected interval.
3. The VLM analyzer processes extracted images using Moondream.
4. Descriptions and object information are prepared for indexing.
5. Telemetry and frame information provide monitoring context.
6. The application stores relevant records in SQLite.
7. The event detector evaluates observations against predefined rules.
8. The alert engine creates and manages security alerts.
9. The frame indexer makes stored observations searchable.
10. The LangChain agent uses application tools to answer user questions.
11. The context manager supports follow-up questions.
12. The Streamlit dashboard presents monitoring information.

## 14. Important Design Decisions

### Local VLM Processing

Moondream is accessed through Ollama. This allows the prototype to run visual analysis locally without depending on a paid hosted vision API.

### SQLite Storage

SQLite provides a simple persistent database for the prototype and avoids the overhead of configuring a separate database server.

### Rule-Based Event Detection

Predefined rules provide explainable event decisions. This reduces the risk of treating every detected person or vehicle as a security threat.

### Separate Agent Tools

The agent accesses application functionality through tools. This separates natural-language interaction from the underlying database and search operations.

### Python Context Management

A Python context manager handles relevant conversational information, supporting follow-up questions without requiring a separate hosted memory service.

### Modular Architecture

The project separates video processing, visual analysis, database operations, indexing, event detection, alert management, agent logic, and dashboard functionality into different modules.

This makes individual components easier to test, maintain, and extend.

## 15. Current Limitations

- The prototype uses synthetic test footage and simulated telemetry.
- It has not been validated with a live drone.
- VLM results depend on image quality and model performance.
- Event detection covers predefined scenarios rather than every possible security incident.
- Production deployment would require additional reliability, security, and scalability testing.

## 16. Future Enhancements

Possible future improvements include:

- Live drone video and telemetry integration.
- Multi-camera monitoring.
- Improved object tracking across consecutive frames.
- More advanced temporal video understanding.
- Additional event detection rules.
- Improved alert delivery and notification integrations.
- Scalable storage for large video datasets.
- Authentication and access control for production use.

---

**Project:** Drone Security Analyst Agent  
**Architecture:** Modular AI-assisted security monitoring pipeline  
**Core technologies:** Python, OpenCV, Moondream, Ollama, LangChain, SQLite, Streamlit, and Pytest
