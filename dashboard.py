"""Stage 4 Streamlit Security Monitoring Dashboard for Drone Security Analyst.

Displays stored SQLite telemetry, Stage 1 simulated records, Stage 2 VLM-analyzed
prerecorded video frames, Stage 3 conversational agent search, and Stage 4 alerts.
Never claims live streaming for prerecorded/simulated records and works fully offline
even when Ollama or any external LLM is unavailable.
"""
from __future__ import annotations

import os
import re
from datetime import datetime, time
from html import escape
from pathlib import Path

import streamlit as st

from src.alert_engine import AlertEngine, normalize_severity, source_badge
from src.config import (
    ALERT_SEVERITIES,
    CATEGORY_PERSON,
    CATEGORY_VEHICLE,
    DB_PATH,
    DEFAULT_LLM_MODEL,
    EVENT_STATUSES,
    SOURCE_SIMULATED,
    SOURCE_VIDEO_MOCK,
    SOURCE_VIDEO_VLM,
)
from src.database import Database, tokenize
from src.frame_indexer import FrameIndexer
from src.video_summarizer import VideoSummarizer
from src.security_agent import OllamaLLMClient, SecurityAnalystAgent

st.set_page_config(
    page_title="Drone Security Analyst Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CUSTOM_CSS = """
<style>
.stApp { background-color: #0B111B; color: #E2E8F0; }
.sec-banner {
    background: linear-gradient(90deg, #111A2B 0%, #162238 100%);
    border: 1px solid #24344D;
    border-left: 4px solid #38BDF8;
    border-radius: 8px;
    padding: 0.85rem 1.1rem;
    margin-bottom: 1rem;
}
.sec-card {
    background-color: #111A2B;
    border: 1px solid #223047;
    border-radius: 8px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.75rem;
}
.badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    margin-right: 6px;
}
.sev-CRITICAL { background: #7F1D1D; color: #FECACA; border: 1px solid #EF4444; }
.sev-HIGH     { background: #7C2D12; color: #FED7AA; border: 1px solid #F97316; }
.sev-MEDIUM   { background: #78350F; color: #FDE68A; border: 1px solid #F59E0B; }
.sev-LOW      { background: #1E3A5F; color: #BAE6FD; border: 1px solid #38BDF8; }
.status-NEW          { background: #4C1D95; color: #DDD6FE; }
.status-ACKNOWLEDGED { background: #1E3A8A; color: #BFDBFE; }
.status-RESOLVED     { background: #064E3B; color: #A7F3D0; }
.src-video_vlm      { background: #065F46; color: #D1FAE5; }
.src-simulated      { background: #334155; color: #E2E8F0; }
.src-video_vlm_mock { background: #581C87; color: #E9D5FF; }
</style>
"""
st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def _get_db_path() -> Path:
    return Path(os.getenv("DRONE_DB_PATH", str(DB_PATH)))


def _init_services(db_path: Path):
    db = Database(db_path)
    idx = FrameIndexer(db)
    idx.initialize()
    engine = AlertEngine(db)
    return db, idx, engine


def _badge_html(text: str, cls: str) -> str:
    return f'<span class="badge {cls}">{text}</span>'


def _render_frame_card(frame: dict, show_image: bool = True) -> None:
    src = frame.get("source_type", SOURCE_SIMULATED)
    objs = frame.get("objects") or []
    obj_str = ", ".join(
        f"{o['name']} [{o['category']}"
        + (f", conf={o['confidence']:.2f}]" if o.get("confidence") is not None else "]")
        for o in objs
    ) or "None detected"

    if frame.get("telemetry_id"):
        tel_str = (
            f"{frame['drone_id']} | lat={frame['latitude']}, lon={frame['longitude']} | "
            f"alt={frame['altitude_m']}m | speed={frame['speed_mps']}m/s"
        )
    else:
        tel_str = "None recorded (telemetry not supplied)"

    st.markdown(
        f"""<div class="sec-card">
            <div>{_badge_html(source_badge(src), f"src-{src}")}
            <strong>[{frame['frame_id']}]</strong> &nbsp; {frame['timestamp'].replace('T', ' ')} &nbsp;|&nbsp; <strong>{frame['location']}</strong></div>
            <div style="margin-top:0.45rem;">{frame['description']}</div>
            <div style="margin-top:0.35rem; font-size:0.85rem; color:#94A3B8;">
                <strong>Objects:</strong> {obj_str}<br/>
                <strong>Telemetry:</strong> {tel_str}
            </div>
        </div>""",
        unsafe_allow_html=True,
    )

    frame_path = frame.get("frame_path")
    if show_image and frame_path:
        img_file = Path(frame_path)
        if img_file.is_file():
            st.image(str(img_file), caption=f"{frame['frame_id']} ({frame.get('video_file') or img_file.name})", width=360)


def main() -> None:
    db_path = _get_db_path()
    db, idx, engine = _init_services(db_path)

    if "agent" not in st.session_state or st.session_state.get("agent_db_path") != str(db_path):
        st.session_state.agent = SecurityAnalystAgent(indexer=idx)
        st.session_state.agent_db_path = str(db_path)
        st.session_state.chat_messages = []

    # Sidebar controls
    with st.sidebar:
        st.title("🛡️ Security Controls")
        st.caption(f"SQLite DB: `{db_path.name}`")

        if st.button("Run Security Alert Detection", width="stretch", type="primary"):
            res = engine.run_detection()
            st.success(
                f"Evaluated {res.frames_evaluated} frame(s): "
                f"{res.events_inserted} new alert(s) stored, {res.duplicates_skipped} duplicate(s) skipped."
            )

        if st.button("Load Stage 1 Sample Data", width="stretch"):
            counts = idx.load_sample_data()
            st.info(f"Inserted {counts['frames']} new sample frame(s) and {counts['security_events']} event(s).")

        st.divider()
        use_llm = st.checkbox("Use local Ollama LLM for Q&A phrasing (optional)", value=False)
        llm_model = DEFAULT_LLM_MODEL
        st.caption("Dashboard & search operate deterministically on SQLite even when Ollama is offline.")

    data = engine.get_dashboard_data()
    metrics = data["metrics"]
    frames_by_id = {f["frame_id"]: f for f in data["frames"]}

    # Header banner (transparent about simulated vs prerecorded sources)
    st.title("Drone Security Analyst — Monitoring Console")
    st.markdown(
        f"""<div class="sec-banner">
            <strong>Data Provenance Notice:</strong> Displaying stored SQLite analysis from
            <strong>{metrics['video_frames']}</strong> prerecorded video VLM frame(s),
            <strong>{metrics['simulated_frames']}</strong> simulated sample frame(s), and
            <strong>{metrics['mock_frames']}</strong> mock test frame(s).
            Records are offline/prerecorded or simulated unless live hardware streaming is explicitly connected.
        </div>""",
        unsafe_allow_html=True,
    )

    # Top KPI row (Overview metrics always visible)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Detected Frames", metrics["total_frames"], f"{metrics['video_frames']} video | {metrics['simulated_frames']} sim")
    k2.metric("Total Security Events", metrics["total_events"])
    k3.metric("Active Alerts", metrics["active_alerts"], f"{metrics['new_alerts']} NEW | {metrics['acknowledged_alerts']} ACK")
    k4.metric("High-Priority Alerts", metrics["high_priority_alerts"], "HIGH + CRITICAL active")

    tab_overview, tab_monitor, tab_alerts, tab_search, tab_history = st.tabs(
        ["Overview", "Frame Monitoring", "Security Alerts", "Search & AI Agent", "Event History"]
    )

    # ---- A. Overview ----
    with tab_overview:
        st.subheader("System Overview")
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Alert Status Breakdown**")
            st.write(
                {
                    "NEW": metrics["new_alerts"],
                    "ACKNOWLEDGED": metrics["acknowledged_alerts"],
                    "RESOLVED": metrics["resolved_alerts"],
                }
            )
            st.markdown("**Frame Sources Breakdown**")
            st.write(
                {
                    "Actual Video VLM (video_vlm)": metrics["video_frames"],
                    "Simulated Sample Data (simulated)": metrics["simulated_frames"],
                    "Mock Test Output (video_vlm_mock)": metrics["mock_frames"],
                }
            )
        with c_right:
            st.markdown("**Active High-Priority Alerts**")
            high_active = [
                a
                for a in data["alerts"]
                if a["status"] != "RESOLVED" and a["severity_normalized"] in ("HIGH", "CRITICAL")
            ]
            if not high_active:
                st.info("No active HIGH or CRITICAL alerts. Click 'Run Security Alert Detection' in the sidebar to evaluate stored frames.")
            else:
                for al in high_active[:5]:
                    st.markdown(
                        f"- **[{al['severity_normalized']}]** `{al['event_id']}` ({al['status']}) — "
                        f"{al['timestamp'].replace('T', ' ')} | {al['location']} | {al['description']}"
                    )

    # ---- B. Frame Monitoring (Live / Stored Feed) ----
    with tab_monitor:
        st.subheader("Frame Monitoring Feed (Prerecorded Video & Simulated Records)")
        f_col1, f_col2 = st.columns(2)
        src_opt = f_col1.selectbox(
            "Filter by source",
            ["All Sources", "Actual Video (video_vlm)", "Simulated (simulated)", "Mock Test (video_vlm_mock)"],
        )
        all_locs = ["All Locations"] + sorted({f["location"] for f in data["frames"]})
        loc_opt = f_col2.selectbox("Filter by location", all_locs)

        filtered_frames = list(reversed(data["frames"]))
        if src_opt == "Actual Video (video_vlm)":
            filtered_frames = [f for f in filtered_frames if f["source_type"] == SOURCE_VIDEO_VLM]
        elif src_opt == "Simulated (simulated)":
            filtered_frames = [f for f in filtered_frames if f["source_type"] == SOURCE_SIMULATED]
        elif src_opt == "Mock Test (video_vlm_mock)":
            filtered_frames = [f for f in filtered_frames if f["source_type"] == SOURCE_VIDEO_MOCK]
        if loc_opt != "All Locations":
            filtered_frames = [f for f in filtered_frames if f["location"] == loc_opt]

        if not filtered_frames:
            st.info("No indexed frames match the selected filters.")
        else:
            for frm in filtered_frames[:25]:
                _render_frame_card(frm, show_image=True)

    # ---- C. Security Alerts ----
    with tab_alerts:
        st.subheader("Security Alerts Queue")
        af1, af2, af3, af4 = st.columns(4)
        sev_filter = af1.selectbox("Severity", ["ALL", *ALERT_SEVERITIES], key="alert_sev")
        stat_filter = af2.selectbox("Status", ["ALL", *EVENT_STATUSES], key="alert_stat")
        alert_dates = sorted({a["timestamp"][:10] for a in data["alerts"]})
        date_filter = af3.selectbox("Date", ["ALL", *alert_dates], key="alert_date")
        src_filter_label = af4.selectbox(
            "Source",
            ["ALL", SOURCE_VIDEO_VLM, SOURCE_SIMULATED, SOURCE_VIDEO_MOCK],
            key="alert_src",
        )

        start_dt = datetime.combine(datetime.strptime(date_filter, "%Y-%m-%d").date(), time.min) if date_filter != "ALL" else None
        end_dt = datetime.combine(datetime.strptime(date_filter, "%Y-%m-%d").date(), time.max) if date_filter != "ALL" else None

        alerts = engine.get_alerts(
            severity=None if sev_filter == "ALL" else sev_filter,
            status=None if stat_filter == "ALL" else stat_filter,
            start=start_dt,
            end=end_dt,
            source_type=None if src_filter_label == "ALL" else src_filter_label,
            alert_ready_only=True,
        )

        if not alerts:
            st.info("No alerts match the selected filters. Run Security Alert Detection in the sidebar to evaluate frames.")
        else:
            for al in alerts:
                sev = al["severity_normalized"]
                status = al["status"]
                src = al.get("source_type", SOURCE_SIMULATED)
                with st.container(border=True):
                    st.markdown(
                        f"**{sev}** | **{status}** | {source_badge(src)}"
                    )
                    st.markdown(
                        f"**{al['event_id']}** | {al['event_type']}"
                    )
                    st.markdown(f"**{al['description']}**")

                    # Security recommendations based on detected alert type
                    event_type = al.get("event_type", "").lower()

                    recommendations = {
                        "person_loitering": "Review the nearby camera footage and ask security personnel to verify the person's identity.",
                        "unauthorized_person_restricted_area": "Immediately verify authorization and inspect the restricted area.",
                        "suspicious_vehicle_presence": "Check the vehicle's registration and monitor its movement.",
                        "boundary_movement": "Inspect the property boundary and check for possible unauthorized access.",
                        "nighttime_unusual_activity": "Review the nighttime footage and verify whether the activity is authorized.",
                        "multiple_detections_restricted": "Review all detected objects and verify access permissions.",
                        "perimeter_activity": "Inspect the perimeter and verify whether the detected movement is authorized.",
                    }

                    recommendation = recommendations.get(
                        event_type,
                        "Review the related frame and verify the activity with security personnel."
                    )

                    st.markdown("**Recommended Security Action**")
                    st.info(recommendation)

                    if sev in ("HIGH", "CRITICAL") and status != "RESOLVED":
                        st.warning("Priority: Prompt security review recommended.")

                    st.caption(
                        f"Timestamp: {al['timestamp'].replace('T', ' ')}"
                        f" | Location: {al['location']}"
                        f" | Related Frame: {al['frame_id']}"
                    )
                b1, b2, b3 = st.columns([1, 1, 4])
                if status == "NEW":
                    if b1.button("Acknowledge", key=f"ack_{al['event_id']}"):
                        engine.acknowledge_alert(al["event_id"])
                        st.rerun()
                if status != "RESOLVED":
                    if b2.button("Resolve", key=f"res_{al['event_id']}"):
                        engine.resolve_alert(al["event_id"])
                        st.rerun()

                rel_frame = frames_by_id.get(al["frame_id"])
                if rel_frame:
                    with b3.expander(f"Inspect Frame {al['frame_id']}"):
                        _render_frame_card(rel_frame, show_image=True)

    # ---- D. Search Interface ----
    with tab_search:
        st.subheader("Search & Conversational AI Analyst")
        s_mode = st.radio(
            "Search Mode",
            ["Conversational AI Agent", "Structured Database Search"],
            horizontal=True,
        )

        if s_mode == "Conversational AI Agent":
            agent: SecurityAnalystAgent = st.session_state.agent
            agent.use_llm = bool(use_llm)
            agent.llm_client = OllamaLLMClient(model_name=llm_model) if use_llm else None

            col_q, col_clr = st.columns([5, 1])
            question = col_q.text_input(
                "Ask a security question (supports follow-ups like 'that person', 'the same vehicle', 'what happened next')",
                placeholder="e.g. Where was the blue Ford F150 seen?",
            )
            if col_clr.button("Clear Context", width="stretch"):
                agent.context.clear_session("dashboard-session")
                st.session_state.chat_messages = []
                st.rerun()
            st.caption("Suggested Questions")

            sug1, sug2, sug3 = st.columns(3)

            if sug1.button("🚶 Main Gate Loitering", key="suggest_gate"):
                q = "Was anyone loitering near the main gate?"
                resp = agent.ask(q, session_id="dashboard-session")
                st.session_state.chat_messages.append({"q": q, "resp": resp})
                st.rerun()

            if sug2.button("🚙 Blue Ford F150", key="suggest_vehicle"):
                q = "Where was the blue Ford F150 spotted?"
                resp = agent.ask(q, session_id="dashboard-session")
                st.session_state.chat_messages.append({"q": q, "resp": resp})
                st.rerun()

            if sug3.button("⏱️ Follow-up Activity", key="suggest_followup"):
                q = "What happened after the person was detected?"
                resp = agent.ask(q, session_id="dashboard-session")
                st.session_state.chat_messages.append({"q": q, "resp": resp})
                st.rerun()

            if st.button("Ask Security Agent", type="primary") and question.strip():
                resp = agent.ask(question, session_id="dashboard-session")
                st.session_state.chat_messages.append({"q": question, "resp": resp})

            for item in reversed(st.session_state.chat_messages):
                resp = item["resp"]
                st.markdown(f"**You:** {item['q']}")
                st.code(resp.answer, language=None)
                if use_llm and not resp.llm_used:
                    st.caption(f"LLM fallback: {resp.llm_status}")
                    # ---- Conversation Context Summary ----
            session = agent.context.get_or_create_session("dashboard-session")

            if session.turns:
                st.markdown("#### Conversation Context Summary")

                col1, col2, col3 = st.columns(3)
                col1.metric("Conversation Turns", len(session.turns))
                col2.metric("Active Frames", len(session.active_frame_ids))
                col3.metric("Active Locations", len(session.active_locations))

                if session.active_objects:
                    st.write("**Detected Objects:**", ", ".join(session.active_objects))

                if session.last_person_object:
                    st.write("**Recently Discussed Person:**", session.last_person_object)

                if session.last_vehicle_object:
                    st.write("**Recently Discussed Vehicle:**", session.last_vehicle_object)

                if session.active_locations:
                    st.write("**Locations:**", ", ".join(session.active_locations))

                if session.first_timestamp and session.last_timestamp:
                    st.write(
                        "**Time Range:**",
                        f"{session.first_timestamp} to {session.last_timestamp}"
                    )

                st.caption(f"Most Recent Question: {session.turns[-1].question}")
            st.divider()
            st.markdown("### Video Summarization")
            st.caption("Generate an evidence-based summary from indexed video frame descriptions.")

            video_files = sorted({
                frame.get("video_file")
                for frame in idx.search_videos(include_mock=True)
                if frame.get("video_file")
            })

            if video_files:
                selected_video = st.selectbox(
                    "Select an indexed video",
                    video_files,
                    key="video_summary_select",
                )

                if st.button("Generate Video Summary", key="generate_video_summary"):
                    result = VideoSummarizer(idx).summarize(selected_video)

                    st.success(result["summary"])
                    st.write("**Indexed frames:**", result["frame_count"])
                    st.write("**Detected objects:**", ", ".join(result["objects"]) or "None")
                    st.write("**Locations:**", ", ".join(result["locations"]) or "Unknown")

                    if result["is_mock_data"]:
                        st.warning("This summary is based on synthetic mock-VLM test data.")
            else:
                st.info("No indexed video frames are available for summarization.")
        else:
            sc1, sc2, sc3, sc4 = st.columns(4)
            kw = sc1.text_input("Object / Description / Event Keyword", placeholder="e.g. Ford F150 or loitering")
            cat_opt = sc2.selectbox("Entity Type", ["All", "People", "Vehicles"])
            loc_search = sc3.selectbox("Location", ["All", *sorted({f["location"] for f in data["frames"]})])
            date_search = sc4.selectbox("Date", ["All", *sorted({f["timestamp"][:10] for f in data["frames"]})])

            cat_val = CATEGORY_PERSON if cat_opt == "People" else (CATEGORY_VEHICLE if cat_opt == "Vehicles" else None)
            loc_val = None if loc_search == "All" else loc_search
            s_dt = datetime.combine(datetime.strptime(date_search, "%Y-%m-%d").date(), time.min) if date_search != "All" else None
            e_dt = datetime.combine(datetime.strptime(date_search, "%Y-%m-%d").date(), time.max) if date_search != "All" else None
            tokens = tokenize(kw) if kw.strip() else None

            matched_frames = db.search_frames(tokens=tokens, location=loc_val, category=cat_val, start=s_dt, end=e_dt)
            matched_events = [
                ev
                for ev in engine.get_alerts(location=loc_val, start=s_dt, end=e_dt, alert_ready_only=False)
                if (not kw.strip() or kw.strip().lower() in (ev["description"] + " " + ev["event_type"]).lower())
            ]

            st.markdown(f"**Matching Frames ({len(matched_frames)})**")
            for mf in matched_frames:
                _render_frame_card(mf, show_image=True)

            st.markdown(f"**Matching Event Descriptions ({len(matched_events)})**")
            for me in matched_events:
                st.markdown(
                    f"- `[{me['event_id']}]` **{me['severity_normalized']}** ({me['status']}) | "
                    f"{me['timestamp'].replace('T', ' ')} | {me['location']} | {me['description']} "
                    f"*(frame: {me['frame_id']}, source: {me['source_label']})*"
                )

    # ---- E. Event History ----
    with tab_history:
        st.subheader("Chronological Event History")
        h1, h2, h3 = st.columns(3)
        h_sev = h1.selectbox("Filter Severity", ["ALL", *ALERT_SEVERITIES], key="hist_sev")
        h_stat = h2.selectbox("Filter Status", ["ALL", *EVENT_STATUSES], key="hist_stat")
        hist_dates = sorted({e["timestamp"][:10] for e in data["event_history"]})
        h_date = h3.selectbox("Filter Date", ["ALL", *hist_dates], key="hist_date")

        hs_dt = datetime.combine(datetime.strptime(h_date, "%Y-%m-%d").date(), time.min) if h_date != "ALL" else None
        he_dt = datetime.combine(datetime.strptime(h_date, "%Y-%m-%d").date(), time.max) if h_date != "ALL" else None

        history_rows = engine.get_alerts(
            severity=None if h_sev == "ALL" else h_sev,
            status=None if h_stat == "ALL" else h_stat,
            start=hs_dt,
            end=he_dt,
            alert_ready_only=False,
        )

        if not history_rows:
            st.info("No security events recorded for the selected filters.")
        else:
            table_rows = [
                {
                    "Event ID": r["event_id"],
                    "Timestamp": r["timestamp"].replace("T", " "),
                    "Severity": r["severity_normalized"],
                    "Status": r["status"],
                    "Event Type": r["event_type"],
                    "Location": r["location"],
                    "Frame ID": r["frame_id"],
                    "Source": r["source_label"],
                    "Description": r["description"],
                    "Evidence": r.get("evidence") or "-",
                    "Acknowledged At": r.get("acknowledged_at") or "-",
                    "Resolved At": r.get("resolved_at") or "-",
                }
                for r in history_rows
            ]
            st.dataframe(table_rows, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
