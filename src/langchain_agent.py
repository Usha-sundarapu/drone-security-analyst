
"""LangChain-powered drone security analyst.

Uses the project's existing FrameIndexer, AgentToolset and ContextManager.
The existing deterministic SecurityAnalystAgent remains available as fallback.
"""

import json
from datetime import datetime
from typing import Optional

from langchain.agents import create_agent
from langchain.tools import tool
from langchain.messages import HumanMessage, AIMessage
from langchain_ollama import ChatOllama

from src.agent_tools import AgentToolset
from src.context_manager import ContextManager


def _parse_datetime(value: Optional[str]):
    """Convert an ISO date/time string to datetime."""
    if not value:
        return None
    return datetime.fromisoformat(value)


def _json_result(value) -> str:
    """Convert tool results into readable JSON."""
    return json.dumps(value, indent=2, default=str)


class LangChainSecurityAgent:
    """LangChain agent connected to the existing drone-security tools."""

    def __init__(
        self,
        indexer,
        context_manager: Optional[ContextManager] = None,
        model_name: str = "llama3.2",
    ):
        self.indexer = indexer
        self.tools = AgentToolset(indexer)
        self.context = context_manager or ContextManager()
        self.model_name = model_name
        self._last_tool_results = []
        self._used_tools = []

        self.llm = ChatOllama(
            model=model_name,
            temperature=0,
        )

        self.agent = create_agent(
            model=self.llm,
            tools=self._build_tools(),
            system_prompt=(
    "You are a Drone Security Analyst for a fixed property. "
    "Answer questions using the available drone-security tools. "

    "TOOL SELECTION RULES: "
    "When asked about a vehicle, car, truck, or a named vehicle, "
    "ALWAYS call search_objects with the vehicle name or description. "
    "When asked about a person, ALWAYS call the people-search tool. "
    "When asked about a location, use the location-search tool. "
    "When asked about a time or time range, use the time-search tool. "
    "Do not use search_by_location for a vehicle-name question. "

    "Search the recorded observations before answering. "
    "Never invent people, vehicles, events, timestamps, or locations. "
    "Clearly say when the records do not contain enough information. "
    "Distinguish simulated observations from real video observations. "
    "Use timestamps and locations when available. "
    "For security concerns, explain the evidence behind your conclusion."
),
        )

    def _capture(self, tool_name, results):
        """Keep track of the evidence returned by tools."""
        self._used_tools.append(tool_name)
        if isinstance(results, list):
            self._last_tool_results.extend(results)
        elif isinstance(results, dict):
            self._last_tool_results.append(results)
        return _json_result(results)

    def _build_tools(self):
        """Wrap existing AgentToolset methods as LangChain tools."""

        @tool
        def list_known_locations() -> str:
            """List all property locations known to the drone security database."""
            return self._capture(
                "list_known_locations",
                self.tools.list_known_locations(),
            )

        @tool
        def search_objects(
            query: str,
            location: Optional[str] = None,
            start: Optional[str] = None,
            end: Optional[str] = None,
        ) -> str:
            """Search indexed drone frames by the name or description of an object or vehicle, such as Blue Ford F150, white sedan, truck, or car. Use this tool whenever the user asks where or when a vehicle or object was spotted."""
            results = self.tools.search_objects(
                query=query,
                location=location,
                start=_parse_datetime(start),
                end=_parse_datetime(end),
            )
            return self._capture("search_objects", results)

        @tool
        def search_people(
            query: Optional[str] = None,
            location: Optional[str] = None,
            start: Optional[str] = None,
            end: Optional[str] = None,
        ) -> str:
            """Search recorded drone observations for people."""
            results = self.tools.search_people(
                query=query,
                location=location,
                start=_parse_datetime(start),
                end=_parse_datetime(end),
            )
            return self._capture("search_people", results)

        @tool
        def search_vehicles(
            query: Optional[str] = None,
            location: Optional[str] = None,
            start: Optional[str] = None,
            end: Optional[str] = None,
        ) -> str:
            """Search recorded drone observations for vehicles."""
            results = self.tools.search_vehicles(
                query=query,
                location=location,
                start=_parse_datetime(start),
                end=_parse_datetime(end),
            )
            return self._capture("search_vehicles", results)

        @tool
        def search_by_location(
            location: str,
            query: Optional[str] = None,
            category: Optional[str] = None,
        ) -> str:
            """Use ONLY when the user provides a physical property area such as Main Gate, Garage, or Parking Area. Do NOT use this tool to search for a vehicle or person by name."""
            results = self.tools.search_by_location(
                location=location,
                query=query,
                category=category,
            )
            return self._capture("search_by_location", results)

        @tool
        def search_by_time(
            start: Optional[str] = None,
            end: Optional[str] = None,
            at_time: Optional[str] = None,
            location: Optional[str] = None,
            category: Optional[str] = None,
            query: Optional[str] = None,
        ) -> str:
            """Search observations within a time range or at a specific time."""
            results = self.tools.search_by_time(
                start=_parse_datetime(start),
                end=_parse_datetime(end),
                at_time=at_time,
                location=location,
                category=category,
                query=query,
            )
            return self._capture("search_by_time", results)

        @tool
        def get_frame_descriptions(
            query: Optional[str] = None,
            frame_id: Optional[str] = None,
            limit: int = 10,
        ) -> str:
            """Retrieve indexed drone video frame descriptions."""
            results = self.tools.get_frame_descriptions(
                frame_id=frame_id,
                query=query,
                limit=limit,
            )
            return self._capture("get_frame_descriptions", results)

        @tool
        def get_telemetry(
            zone: Optional[str] = None,
            frame_id: Optional[str] = None,
            start: Optional[str] = None,
            end: Optional[str] = None,
        ) -> str:
            """Retrieve drone telemetry associated with a zone, frame or time range."""
            results = self.tools.get_telemetry(
                zone=zone,
                frame_id=frame_id,
                start=_parse_datetime(start),
                end=_parse_datetime(end),
            )
            return self._capture("get_telemetry", results)

        return [
            list_known_locations,
            search_objects,
            search_people,
            search_vehicles,
            search_by_location,
            search_by_time,
            get_frame_descriptions,
            get_telemetry,
        ]

    @staticmethod
    def _answer_text(message) -> str:
        """Extract readable text from a LangChain response message."""
        content = message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in content
            )
        return str(content)

    def ask(self, question: str, session_id: str = "default") -> str:
        """Answer a question using LangChain tools and conversation context."""
        self._last_tool_results = []
        self._used_tools = []

        history = self.context.get_history(session_id)
        messages = []

        # Restore previous conversation turns for follow-up questions.
        for turn in history:
            messages.append(HumanMessage(content=turn.question))
            messages.append(AIMessage(content=turn.answer))

        messages.append(HumanMessage(content=question))

        response = self.agent.invoke({"messages": messages})
        answer = self._answer_text(response["messages"][-1])

        # Save the question, answer and retrieved evidence in project context.
        self.context.record_turn(
            session_id=session_id,
            question=question,
            answer=answer,
            tool_used=", ".join(dict.fromkeys(self._used_tools)) or "none",
            frames=self._last_tool_results,
            is_follow_up=bool(history),
        )

        return answer
