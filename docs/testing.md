# Drone Security Analyst Agent - Testing and Validation



## 1. Testing Overview



Testing was performed to verify the core functionality of the Drone Security Analyst Agent, including database operations, video processing, visual analysis, frame indexing, security event detection, alert management, and conversational agent functionality.



The project uses Pytest for automated testing.



The testing process includes:

- Automated unit and integration tests.

- Database validation.

- Video-processing checks.

- Object and location search validation.

- Security event and alert lifecycle checks.

- Conversational agent and context-management checks.

- Synthetic video experiments.



## 2. Test Environment



| Item | Configuration |

|---|---|

| Programming language | Python |

| Test framework | Pytest |

| Video processing | OpenCV |

| Vision-language model | Moondream through Ollama |

| Database | SQLite |

| Agent framework | LangChain |

| Operating environment | Windows PowerShell |

| Test footage | Synthetic video |



## 3. Automated Test Results



The complete automated test suite was executed using:



```powershell

python -m pytest -v

```



### Latest verified result



| Metric | Result |

|---|---:|

| Total tests passed | 44 |

| Tests failed | 0 |

| Warnings | 17 |

| Execution time | 19.35 seconds |



**Result: All 44 automated tests passed.**



The test run produced 17 warnings. These did not prevent the test suite from completing successfully. The warnings should be reviewed separately, particularly where third-party asynchronous or deprecation behavior is involved.



## 4. Functional Test Scenarios



The following scenarios describe the important application behaviors exercised or demonstrated during development.



| Test ID | Test scenario | Expected behavior |

|---|---|---|

| TC-01 | Initialize database | Database tables are created successfully |

| TC-02 | Load sample data | Sample records are inserted without unnecessary duplicates |

| TC-03 | Retrieve telemetry | Stored telemetry records can be displayed |

| TC-04 | Retrieve frames | Indexed frame records can be displayed |

| TC-05 | Search by object | Matching observations are returned |

| TC-06 | Search by location | Observations from the requested location are returned |

| TC-07 | Search by timestamp | Observations within the requested time range are returned |

| TC-08 | Search vehicles | Vehicle observations can be retrieved |

| TC-09 | Search persons | Person observations can be retrieved |

| TC-10 | Process synthetic video | Selected frames are extracted and processed |

| TC-11 | Analyze an image | VLM produces a description and object information |

| TC-12 | Detect security events | Supported predefined event conditions are identified |

| TC-13 | Generate alerts | Detected security events can produce alerts |

| TC-14 | Acknowledge an alert | Alert status changes to acknowledged |

| TC-15 | Resolve an alert | Alert status changes to resolved |

| TC-16 | Ask a security question | Agent retrieves relevant indexed observations |

| TC-17 | Ask a follow-up question | Context from the current conversation helps resolve references |



Note: The table describes functional scenarios. The 44-test Pytest result is the verified automated test count; the table should not be interpreted as a separate count of 17 automated test cases.



## 5. Video Processing Experiment



A synthetic six-second test video was created using the project's video-generation script.



The video contains simulated scenes representing:

- A blue vehicle in a garage.

- A person near a main gate.



The test video was processed using OpenCV and the Moondream model through Ollama.



Example processing command:



```powershell

python app.py process-video --input data/test_video.mp4 --interval 2 --location "Test Property" --provider ollama --model moondream

```



The processing experiment used:

- Video frame rate: 10 FPS.

- Video resolution: 640 x 360.

- Video duration: 6 seconds.

- Extraction interval: 2 seconds.

- Expected extracted frames: 3.



The VLM analyzer was separately checked against synthetic vehicle and person frames. It successfully returned object information for the tested examples.



The test footage is synthetic and should not be treated as evidence of real-world detection accuracy.



## 6. Object Search Validation



The application was tested using the sample vehicle observation.



Example:



```powershell

python app.py vehicles

```



Verified sample observation:



- Frame ID: FRM-0003

- Timestamp: 2025-01-15 12:00:00

- Location: Garage

- Object: Blue Ford F150

- Description: Parked in front of the left bay door.



This confirms that the sample vehicle observation can be retrieved from the indexed records.



## 7. Security Event and Alert Validation



The sample security data includes a person-loitering scenario near the main gate.



Example alert:



- Event ID: EVT-0002

- Severity: HIGH

- Event type: loitering

- Timestamp: 2025-01-16 00:01:00

- Location: Main Gate

- Status: NEW



The alert lifecycle was manually demonstrated.



### Acknowledgement



```powershell

python app.py acknowledge-alert EVT-0002

```



Expected result: The alert is marked as acknowledged.



### Resolution



```powershell

python app.py resolve-alert EVT-0002

```



Expected result: The alert is marked as resolved.



This demonstrates that the alert system supports status tracking rather than only generating alert messages.



## 8. Conversational Agent Validation

The dashboard's deterministic SecurityAnalystAgent was tested with questions about stored observations.

Example interaction:

**Question:** Where was the blue Ford F150 spotted?

**Expected information:** The vehicle was spotted at the garage at 12:00.

**Follow-up question:** What vehicle was spotted there?

The dashboard's context manager resolved the previously discussed vehicle and location and retrieved the corresponding observation.

A separate question about loitering near the main gate also retrieved the simulated person observation at 00:01.

The LangChain agent provides a separate natural-language interface and is not currently integrated with this context manager.

These demonstrations validate basic retrieval and follow-up behavior. They do not establish general-purpose reasoning accuracy.
## 9. Dynamic Input and Edge-Case Testing



The system accepts configurable video inputs and search parameters.



The following cases should be included in further validation:



| Scenario | Input variation | Expected safe behavior |

|---|---|---|

| Different video duration | Short and long videos | Process available frames without assuming a fixed duration |

| Different extraction interval | Smaller or larger interval | Extract frames according to the configured interval |

| Invalid video path | Nonexistent file | Display a clear processing error |

| Empty video | Video with no readable frames | Report that no frames could be processed |

| No matching object | Search for an absent object | Return no matching observations |

| Unknown location | Search for an unrecorded location | Return no matching observations |

| Empty search result | Time range without records | Avoid inventing observations |

| Malformed VLM response | Incomplete or invalid JSON | Handle parsing failure safely |

| Repeated alert condition | Same event processed again | Avoid creating unnecessary duplicate alerts |



These are validation scenarios and expected behaviors; they should not be described as passed tests unless they have been executed and recorded.



## 10. Emergency and Alert Response Validation



The prototype includes predefined security scenarios and an alert lifecycle.



Emergency-response validation should consider:



1. A supported security event is detected.

2. An alert is created with its event type, severity, timestamp, and location.

3. The alert appears in the alert listing.

4. An operator acknowledges the alert.

5. The operator resolves the alert after review.

6. The alert status remains available for later inspection.



Additional failure scenarios to test include:

- Ollama service unavailable.

- Requested VLM model unavailable.

- Video file cannot be opened.

- Database cannot be accessed.

- Invalid or incomplete model output.



The system should report processing errors clearly and should not silently invent detections when a dependency fails.



## 11. Known Limitations



- The test video is synthetic.

- Telemetry is simulated rather than collected from a live drone.

- Only selected security scenarios are represented.

- VLM performance has not been evaluated on a large real-world surveillance dataset.

- Automated test success does not guarantee real-world security accuracy.

- Further testing is required for large video files, long-running monitoring, and live drone integration.



## 12. Conclusion



The project completed its latest automated test run with 44 passing tests and no test failures.



Functional demonstrations also covered video processing, VLM analysis on synthetic frames, indexed object retrieval, security alerts, alert status transitions, and conversational follow-up questions.



The current prototype demonstrates the main components of an AI-assisted drone security monitoring workflow. Additional real-world footage, live telemetry, and failure-injection testing would be required before production deployment.









## 11. Scalability Benchmark

A local synthetic scalability benchmark was executed using isolated temporary SQLite databases. The test inserted and searched frame records at three dataset sizes.

| Dataset Size | Frames Inserted | Search Results | Insertion Time | Search Time |
|---:|---:|---:|---:|---:|
| 100 | 100 | 100 | 0.0141 s | 0.0060 s |
| 500 | 500 | 500 | 0.0240 s | 0.0114 s |
| 1,000 | 1,000 | 1,000 | 0.0366 s | 0.0199 s |

**Result:** All three test sizes passed. Every inserted frame was returned by the search query.

**Method:** The benchmark used synthetic frame records and temporary databases. It measured batch insertion and object-description search time.

**Limitation:** These results represent a small local database benchmark, not a production-scale or real-time drone performance test.

## 13. Bonus Feature Validation

### Video Summarization

The dashboard video summarization feature was manually demonstrated using `test_video.mp4`.

**Observed result:**
- Indexed frames: 21
- Detected objects: vehicle and person
- Location: Test Property
- The dashboard displayed a summary based on indexed frame descriptions.
- The dashboard clearly identified the data as synthetic mock-VLM test data.

The summarizer produces an evidence-based summary from stored frame descriptions; it does not claim independent semantic understanding of the complete video.

### Suggested Questions and Contextual Follow-Ups

The dashboard provides three suggested security questions covering main-gate loitering, vehicle detection, and follow-up activity.

The suggested questions and conversational follow-up functionality were manually demonstrated. The analyst uses conversation context to interpret references to previously discussed objects and locations.

**Result:** Both bonus features were demonstrated successfully in the dashboard and recorded for the submission.
