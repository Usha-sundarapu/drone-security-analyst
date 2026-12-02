# Drone Security Analyst Agent â€” Feature Specification



## 1. Overview



The Drone Security Analyst Agent is an AI-assisted security monitoring system designed for properties monitored by docked drones. It processes drone video frames and telemetry data to identify objects, understand activities, maintain searchable records, and generate security alerts.



The system helps property owners monitor their premises, identify unusual activities, and retrieve important security information without manually reviewing hours of video footage.



## 2. Value to Property Owners



The agent enhances property security through automated video analysis, contextual event detection, searchable frame records, and rule-based security alerts.



It helps property owners:

- Identify vehicles and people entering or moving around the property.

- Detect potentially suspicious activities, such as loitering near restricted areas.

- Search historical security records using timestamps, object names, and locations.

- Receive alerts about important security events.



## 3. Key Functional Requirements



**Requirement 1: Video and Telemetry Processing**



The system shall process prerecorded or simulated drone video frames and telemetry information. It shall use a Vision-Language Model (VLM) to generate frame descriptions and identify objects such as vehicles and people.



**Requirement 2: Frame Indexing and Contextual Search**



The system shall store analyzed frames, timestamps, locations, detected objects, and available telemetry in an SQLite database. Users shall be able to search records by object, location, or time and ask contextual follow-up questions through the AI agent.



**Requirement 3: Security Event Detection and Alerts**



The system shall evaluate stored frame information using predefined security rules. It shall generate alerts for events such as vehicle sightings, loitering, and perimeter activity, with severity levels and alert status management.



## 4. Scope and Assumptions



- The prototype uses simulated sample records and prerecorded test video.

- Video analysis uses the Moondream VLM through Ollama.

- SQLite is used for persistent storage and frame indexing.

- Security events are generated using predefined rules.

- Live drone hardware streaming is outside the current prototype scope.



## 5. Expected Outcomes



The system should produce contextual records such as:



- Blue Ford F150 spotted at garage, 12:00.

- Person loitering at main gate, 00:01.

- Searchable frame records containing timestamps, locations, and detected objects.



The prototype demonstrates how AI-assisted video analysis, contextual search, and automated alert generation can support property security monitoring.

**Prototype Scope and Assumptions**



This prototype demonstrates drone security monitoring using simulated telemetry, prerecorded video footage, and AI-assisted frame analysis. It generates searchable records and rule-based security alerts. Live drone hardware streaming is outside the scope of the current prototype.


