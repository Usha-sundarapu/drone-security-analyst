"""Command-line entry point for the Drone Security Analyst (Stages 1, 2 & 3).

Examples:
    python app.py init
    python app.py load-sample
    python app.py demo
    python app.py search-object "blue ford f150"
    python app.py process-video --input data/sample_video.mp4
    python app.py search-videos --query "person"
    python app.py ask "Where was the blue Ford F150 seen?"
    python app.py chat
"""
import argparse
import sys
from datetime import datetime
from typing import List, Optional

from src.alert_engine import AlertEngine
from src.config import (
    ALERT_SEVERITIES,
    DB_PATH,
    DEFAULT_FRAME_INTERVAL_SEC,
    DEFAULT_LLM_MODEL,
    DEFAULT_VIDEO_LOCATION,
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_PROVIDER,
    EVENT_STATUSES,
    FRAMES_DIR,
)
from src.database import Database
from src.frame_indexer import FrameIndexer, resolve_time_of_day, sample_midnight
from src.models import parse_ts
from src.security_agent import OllamaLLMClient, SecurityAnalystAgent
from src.langchain_agent import LangChainSecurityAgent
from src.video_processor import VideoProcessingError, process_video
from src.vlm_analyzer import create_vlm_analyzer


def parse_user_datetime(text: str) -> datetime:
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(f"Invalid datetime '{text}'. Use 'YYYY-MM-DD HH:MM'.")


def hhmm(ts: str) -> str:
    return parse_ts(ts).strftime("%H:%M")


def _format_object(obj: dict) -> str:
    conf = obj.get("confidence")
    if conf is not None:
        return f"{obj['name']} [{obj['category']}, conf={conf:.2f}]"
    return f"{obj['name']} [{obj['category']}]"


def print_frames(frames: List[dict], title: str) -> None:
    print(f"\n=== {title} ({len(frames)} result{'s' if len(frames) != 1 else ''}) ===")
    if not frames:
        print("  (no matching frames)")
    for f in frames:
        objs = ", ".join(_format_object(o) for o in f["objects"]) or "none"
        print(f"[{f['frame_id']}] {f['timestamp'].replace('T', ' ')} | {f['location']}")
        print(f"    {f['description']}")
        print(f"    Objects: {objs}")
        if f.get("telemetry_id"):
            print(f"    Telemetry: {f['drone_id']} lat={f['latitude']} lon={f['longitude']} "
                  f"alt={f['altitude_m']}m speed={f['speed_mps']}m/s | source: {f['source_type']}")
        else:
            print(f"    Telemetry: none (not supplied) | source: {f['source_type']}")
        if f.get("video_file") or f.get("frame_path"):
            print(f"    Video: {f.get('video_file') or '-'} | Frame: {f.get('frame_path') or '-'}")


def print_events(events: List[dict], title: str) -> None:
    print(f"\n=== {title} ({len(events)}) ===")
    for e in events:
        flag = "ALERT-READY" if e["alert_ready"] else "LOG"
        print(f"[{e['event_id']}] {flag} | {e['severity'].upper()} | {e['event_type']} | "
              f"{e['timestamp'].replace('T', ' ')} | {e['location']} | {e['description']} "
              f"(source: {e['source_type']})")


def print_video_summary(summary) -> None:
    meta = summary.metadata
    print("\n=== VIDEO PROCESSING SUMMARY ===")
    print(f"Video filename      : {summary.video_filename}")
    print(f"Video metadata      : {meta.fps:.2f} fps | {meta.width}x{meta.height} | {meta.duration_seconds:.2f}s")
    print(f"Total video frames  : {summary.total_frames}")
    print(f"Frames extracted    : {summary.frames_extracted} (saved under {summary.output_dir})")
    print(f"Frames analyzed     : {summary.frames_analyzed}")
    print(f"Frames stored in DB : {summary.frames_stored}")
    print(f"VLM provider/model  : {summary.vlm_provider} / {summary.vlm_model}")
    avail_label = "AVAILABLE" if summary.vlm_available else "UNAVAILABLE"
    print(f"VLM status          : {avail_label} - {summary.vlm_status}")
    if summary.is_mock:
        print("NOTE: Mock VLM was used (FOR AUTOMATED TESTING ONLY - not real AI detections).")
    if not summary.vlm_available:
        print("NOTE: VLM is unavailable. Extracted frames were saved to disk, and NO fabricated "
              "descriptions were written to SQLite.")
    if summary.errors:
        print("Errors:")
        for err in summary.errors:
            print(f"  - {err}")


def run_demo(idx: FrameIndexer) -> None:
    print("NOTE: all records below are SIMULATED sample data, not real model detections.\n")
    ford = idx.search_by_object("blue ford f150")
    for f in ford:
        for e in idx.db.get_events(frame_id=f["frame_id"]):
            print("LOG:")
            print(f"{e['description']}, {hhmm(e['timestamp'])}.\n")
    for e in idx.alert_ready_events():
        if e["event_type"] == "loitering":
            print("ALERT-READY EVENT:")
            print(f"{e['description']}, {hhmm(e['timestamp'])}.\n")
    print("INDEXED FRAMES: searchable records with timestamps, locations, objects and descriptions.")
    print_frames(ford, "Search: Blue Ford F150")
    print_frames(idx.search_by_object("person near main gate"), "Search: Person near main gate")
    print_frames(idx.search_by_location("garage"), "Search: All events at the garage")
    print_frames(idx.search_around_midnight(30), "Search: Events around midnight (23:30 - 00:30)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Drone Security Analyst - Stage 1 & 2 CLI")
    p.add_argument("--db", default=str(DB_PATH), help="Path to SQLite database file")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="Create database and tables")
    sub.add_parser("load-sample", help="Insert simulated sample data (safe to repeat)")
    sub.add_parser("demo", help="Init + load sample data + run the demonstration searches")
    t = sub.add_parser("telemetry", help="Display drone telemetry")
    t.add_argument("--zone"); t.add_argument("--limit", type=int)
    fr = sub.add_parser("frames", help="List indexed frames")
    fr.add_argument("--limit", type=int)
    ev = sub.add_parser("events", help="List security events")
    ev.add_argument("--alerts-only", action="store_true")
    so = sub.add_parser("search-object", help="Search frames by object/description text")
    so.add_argument("query")
    sl = sub.add_parser("search-location", help="Search frames by location")
    sl.add_argument("location")
    st = sub.add_parser("search-time", help="Search frames by timestamp")
    g = st.add_mutually_exclusive_group(required=True)
    g.add_argument("--start", type=parse_user_datetime, help="'YYYY-MM-DD HH:MM' (use with --end)")
    g.add_argument("--around", type=parse_user_datetime, help="Center datetime 'YYYY-MM-DD HH:MM'")
    g.add_argument("--at", help="Time of day HH:MM mapped onto the sample night (e.g. 00:01)")
    g.add_argument("--midnight", action="store_true", help="Around the sample midnight")
    st.add_argument("--end", type=parse_user_datetime)
    st.add_argument("--minutes", type=int, default=30, help="Window half-width (default 30)")
    sub.add_parser("vehicles", help="All vehicle-related frames")
    sub.add_parser("persons", help="All person-related frames")

    pv = sub.add_parser("process-video", help="Extract frames from a video and analyze with a VLM")
    pv.add_argument("--input", required=True, help="Path to input video file (e.g. data/sample_video.mp4)")
    pv.add_argument("--interval", type=float, default=DEFAULT_FRAME_INTERVAL_SEC,
                    help=f"Frame extraction interval in seconds (default {DEFAULT_FRAME_INTERVAL_SEC})")
    pv.add_argument("--start-time", type=parse_user_datetime, default=None,
                    help="Video starting timestamp 'YYYY-MM-DD HH:MM[:SS]' (default: current time)")
    pv.add_argument("--output-dir", default=str(FRAMES_DIR),
                    help=f"Directory to save extracted frames (default {FRAMES_DIR})")
    pv.add_argument("--location", default=DEFAULT_VIDEO_LOCATION,
                    help=f"Optional location label for video frames (default '{DEFAULT_VIDEO_LOCATION}')")
    pv.add_argument("--provider", default=DEFAULT_VLM_PROVIDER, choices=("ollama", "mock"),
                    help=f"VLM provider (default {DEFAULT_VLM_PROVIDER}; 'mock' is for testing only)")
    pv.add_argument("--model", default=None,
                    help=f"VLM model name (default {DEFAULT_VLM_MODEL} for ollama)")

    sv = sub.add_parser("search-videos", help="Search processed video frames")
    sv.add_argument("--query", "-q", default=None, help="Search object/description text")
    sv.add_argument("--location", default=None, help="Filter by location")
    sv.add_argument("--video", default=None, help="Filter by video filename")
    sv.add_argument("--start", type=parse_user_datetime, default=None, help="Start datetime 'YYYY-MM-DD HH:MM'")
    sv.add_argument("--end", type=parse_user_datetime, default=None, help="End datetime 'YYYY-MM-DD HH:MM'")
    sv.add_argument("--include-mock", action="store_true", help="Include mock VLM test records")
    sv.add_argument("--limit", type=int, default=None, help="Maximum number of results")

    ask_p = sub.add_parser("ask", help="Ask the security analyst agent a natural-language question")
    ask_p.add_argument("question", help="Natural-language security question")
    ask_p.add_argument("--session", default="default", help="Conversation session ID")
    ask_p.add_argument("--source", choices=("all", "video", "simulated", "mock"), default=None,
                       help="Restrict search to a specific data source")
    ask_p.add_argument("--use-llm", action="store_true",
                       help="Optionally summarize grounded DB results with local Ollama LLM if available")
    ask_p.add_argument("--llm-model", default=DEFAULT_LLM_MODEL,
                       help=f"Ollama LLM model name when --use-llm is enabled (default {DEFAULT_LLM_MODEL})")
    
    ask_p.add_argument(
    "--use-langchain",
    action="store_true",
    help="Use the LangChain drone security agent with local Ollama",
)    

    chat_p = sub.add_parser("chat", help="Start an interactive multi-turn security analyst chat session")
    chat_p.add_argument("--session", default="interactive", help="Conversation session ID")
    chat_p.add_argument("--use-llm", action="store_true",
                        help="Optionally summarize grounded DB results with local Ollama LLM if available")
    chat_p.add_argument("--llm-model", default=DEFAULT_LLM_MODEL,
                        help=f"Ollama LLM model name when --use-llm is enabled (default {DEFAULT_LLM_MODEL})")

    sub.add_parser("detect-events", help="Run rule-based security event detection on stored frames")

    al_p = sub.add_parser("alerts", help="List and filter security alerts")
    al_p.add_argument("--severity", choices=ALERT_SEVERITIES, default=None, help="Filter by severity")
    al_p.add_argument("--status", choices=EVENT_STATUSES, default=None, help="Filter by status")
    al_p.add_argument("--location", default=None, help="Filter by location")
    al_p.add_argument("--start", type=parse_user_datetime, default=None, help="Start datetime 'YYYY-MM-DD HH:MM'")
    al_p.add_argument("--end", type=parse_user_datetime, default=None, help="End datetime 'YYYY-MM-DD HH:MM'")

    ack_p = sub.add_parser("acknowledge-alert", help="Mark a security alert as ACKNOWLEDGED")
    ack_p.add_argument("event_id", help="Alert event ID")

    res_p = sub.add_parser("resolve-alert", help="Mark a security alert as RESOLVED")
    res_p.add_argument("event_id", help="Alert event ID")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    idx = FrameIndexer(Database(args.db))
    idx.initialize()  # idempotent: creates DB/tables if missing

    if args.command == "init":
        print(f"Database ready at {args.db}")
        print("Tables: " + ", ".join(idx.db.table_names()))
    elif args.command == "load-sample":
        print("Inserted new rows:", idx.load_sample_data())
        print("Total rows:", idx.db.count_rows())
    elif args.command == "demo":
        idx.load_sample_data()
        run_demo(idx)
    elif args.command == "telemetry":
        rows = idx.db.get_telemetry(zone=args.zone, limit=args.limit)
        print(f"\n=== TELEMETRY ({len(rows)}) - simulated ===")
        for r in rows:
            print(f"[{r['telemetry_id']}] {r['timestamp'].replace('T', ' ')} | {r['drone_id']} | "
                  f"{r['zone']} | lat={r['latitude']} lon={r['longitude']} "
                  f"alt={r['altitude_m']}m speed={r['speed_mps']}m/s")
    elif args.command == "frames":
        print_frames(idx.db.search_frames(limit=args.limit), "INDEXED FRAMES")
    elif args.command == "events":
        print_events(idx.db.get_events(alert_ready_only=args.alerts_only), "SECURITY EVENTS")
    elif args.command == "search-object":
        print_frames(idx.search_by_object(args.query), f"Object search: {args.query}")
    elif args.command == "search-location":
        print_frames(idx.search_by_location(args.location), f"Location search: {args.location}")
    elif args.command == "vehicles":
        print_frames(idx.vehicle_frames(), "Vehicle-related frames")
    elif args.command == "persons":
        print_frames(idx.person_frames(), "Person-related frames")
    elif args.command == "search-time":
        if args.start:
            if not args.end:
                print("Error: --start requires --end", file=sys.stderr)
                return 2
            frames = idx.search_by_time_range(args.start, args.end)
            title = f"Time range {args.start:%Y-%m-%d %H:%M} to {args.end:%Y-%m-%d %H:%M}"
        elif args.around:
            frames = idx.search_around(args.around, args.minutes)
            title = f"Within {args.minutes} min of {args.around:%Y-%m-%d %H:%M}"
        elif args.at:
            center = resolve_time_of_day(args.at)
            frames = idx.search_around(center, args.minutes)
            title = f"Within {args.minutes} min of {center:%Y-%m-%d %H:%M}"
        else:
            frames = idx.search_around(sample_midnight(), args.minutes)
            title = f"Around midnight (+/- {args.minutes} min)"
        print_frames(frames, title)
    elif args.command == "process-video":
        try:
            analyzer = create_vlm_analyzer(provider=args.provider, model=args.model)
            summary = process_video(
                video_path=args.input,
                indexer=idx,
                analyzer=analyzer,
                interval_seconds=args.interval,
                start_time=args.start_time,
                location=args.location,
                output_dir=args.output_dir,
            )
        except (VideoProcessingError, ValueError) as exc:
            print(f"Error processing video: {exc}", file=sys.stderr)
            return 2
        print_video_summary(summary)
    elif args.command == "search-videos":
        if (args.start and not args.end) or (args.end and not args.start):
            print("Error: --start and --end must be used together", file=sys.stderr)
            return 2
        frames = idx.search_videos(
            query=args.query,
            location=args.location,
            video_file=args.video,
            start=args.start,
            end=args.end,
            include_mock=args.include_mock,
            limit=args.limit,
        )
        print_frames(frames, "Video frame search")
    
    elif args.command == "ask":
        if args.use_langchain:
            if args.source is not None:
                print("[Note: LangChain mode currently searches all available sources.]")
            agent = LangChainSecurityAgent(
                indexer=idx,
                model_name=args.llm_model,
            )
            print(agent.ask(args.question, session_id=args.session))
        else:
            llm_client = OllamaLLMClient(model_name=args.llm_model) if args.use_llm else None
            agent = SecurityAnalystAgent(
                indexer=idx,
                llm_client=llm_client,
                use_llm=args.use_llm,
            )
            resp = agent.ask(args.question, session_id=args.session, source_scope=args.source)
            print(resp.answer)
            if args.use_llm and not resp.llm_used:
                print(f"\n[Note: {resp.llm_status}]")


    elif args.command == "chat":
        llm_client = OllamaLLMClient(model_name=args.llm_model) if args.use_llm else None
        agent = SecurityAnalystAgent(indexer=idx, llm_client=llm_client, use_llm=args.use_llm)
        print(f"Drone Security Analyst Chat (session: {args.session})")
        print("Commands: /history, /clear, /exit")
        while True:
            try:
                user_input = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting chat.")
                break
            if not user_input:
                continue
            if user_input.lower() in ("/exit", "exit", "quit", "/quit"):
                print("Exiting chat.")
                break
            if user_input.lower() == "/clear":
                agent.context.clear_session(args.session)
                print("Session context cleared.")
                continue
            if user_input.lower() == "/history":
                turns = agent.context.get_history(args.session)
                if not turns:
                    print("(no turns in this session)")
                for i, turn in enumerate(turns, start=1):
                    print(f"{i}. Q: {turn.question} -> tool={turn.tool_used}, frames={list(turn.matched_frame_ids)}")
                continue
            resp = agent.ask(user_input, session_id=args.session)
            print(f"\nAgent> {resp.answer}")
            if args.use_llm and not resp.llm_used:
                print(f"[Note: {resp.llm_status}]")
    elif args.command == "detect-events":
        engine = AlertEngine(idx.db)
        res = engine.run_detection()
        print(f"Frames evaluated   : {res.frames_evaluated}")
        print(f"Events detected    : {res.events_detected}")
        print(f"New alerts stored  : {res.events_inserted}")
        print(f"Duplicates skipped : {res.duplicates_skipped}")
    elif args.command == "alerts":
        engine = AlertEngine(idx.db)
        rows = engine.get_alerts(
            severity=args.severity,
            status=args.status,
            location=args.location,
            start=args.start,
            end=args.end,
        )
        print(f"\n=== SECURITY ALERTS ({len(rows)}) ===")
        for e in rows:
            print(f"[{e['event_id']}] {e['severity_normalized']} | {e['status']} | {e['event_type']} | "
                  f"{e['timestamp'].replace('T', ' ')} | {e['location']} | frame={e['frame_id']} | "
                  f"{e['description']} (source: {e['source_type']})")
    elif args.command == "acknowledge-alert":
        engine = AlertEngine(idx.db)
        if engine.acknowledge_alert(args.event_id):
            print(f"Alert {args.event_id} marked ACKNOWLEDGED.")
        else:
            print(f"Alert not found: {args.event_id}", file=sys.stderr)
            return 2
    elif args.command == "resolve-alert":
        engine = AlertEngine(idx.db)
        if engine.resolve_alert(args.event_id):
            print(f"Alert {args.event_id} marked RESOLVED.")
        else:
            print(f"Alert not found: {args.event_id}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
