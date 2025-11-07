import argparse
import json
import os
import re
import sys
import webbrowser
from pathlib import Path
from typing import Optional

from crewai import Agent, Crew, Process, Task
from crewai_tools import SerpApiGoogleSearchTool
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class AnalysisOutput(BaseModel):
    summary: str = Field(
        ...,
        description="Concise synthesis of the article summaries, 4-6 bullet points at most.",
    )
    recommendation: str = Field(
        ...,
        description="One-word directive such as BUY, SELL, or HOLD that reflects the overall analysis.",
    )
    rationale: str = Field(
        ...,
        description="Short explanation (2-3 sentences) of why the recommendation was made today.",
    )
    confidence: float = Field(
        ...,
        description="Confidence score between 0 and 1 based on the strength and agreement of sources.",
    )


class ArticleDigest(BaseModel):
    title: str
    publisher: str
    publication_date: Optional[str] = Field(
        None, description="ISO formatted date string when available."
    )
    url: str
    bullets: list[str] = Field(
        ...,
        min_length=3,
        max_length=4,
        description="Key takeaways for the article (3-4 bullets).",
    )


class ArticleReference(BaseModel):
    title: str
    publisher: Optional[str] = None
    publication_date: Optional[str] = Field(
        None, description="ISO formatted date string when available."
    )
    summary: str
    url: str


class SearchResults(BaseModel):
    articles: list[ArticleReference] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Sanitized list of candidate articles.",
    )


class ArticleDigestList(BaseModel):
    articles: list[ArticleDigest] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Detailed digests ready for synthesis.",
    )


class SynthesisSummary(BaseModel):
    overarching_trends: list[str] = Field(
        ..., min_length=1, description="Key cross-article narratives."
    )
    bullish_signals: list[str] = Field(
        ..., min_length=1, description="Bullish data points or perspectives."
    )
    bearish_signals: list[str] = Field(
        ..., min_length=1, description="Bearish data points or perspectives."
    )
    catalysts: list[str] = Field(
        ..., min_length=1, description="Upcoming events or triggers to watch."
    )
    risks: list[str] = Field(
        ..., min_length=1, description="Downside risks or uncertainties."
    )


def ensure_env() -> None:
    """Load environment variables and validate required keys."""
    load_dotenv()
    missing = [
        key
        for key in ("OPENAI_API_KEY", "SERPAPI_API_KEY")
        if not os.environ.get(key)
    ]
    if missing:
        missing_list = ", ".join(missing)
        raise RuntimeError(
            f"Missing required environment variables: {missing_list}. "
            "Populate them in the .env file or export them before running."
        )


def build_crew(topic: str, model: Optional[str] = None) -> Crew:
    """Create the crew with all agents and tasks wired together."""
    ensure_env()

    llm_model = model or "gpt-4o-mini"
    llm = ChatOpenAI(model=llm_model, temperature=0.2)

    search_params = {
        "num": 10,
        "tbs": "cdr:1,cd_min:10/01/2025,cd_max:10/31/2025",
        "sort": "date",
    }
    search_tool = SerpApiGoogleSearchTool(params=search_params)

    search_agent = Agent(
        role="Google Search Agent",
        goal="Surface the sharpest October 2025 coverage on the requested topic.",
        backstory=(
            "Seasoned market researcher who can zero in on timely, high-signal articles "
            "from reputable sources within a specific month."
        ),
        tools=[search_tool],
        llm=llm,
        verbose=True,
    )

    curator_agent = Agent(
        role="Signal Curator",
        goal="Filter, deduplicate, and standardize the raw search haul into the 10 strongest leads.",
        backstory=(
            "A meticulous editor from Team Dai-Gurren who trims noise, enforces the date window, "
            "and ensures we only pursue authoritative October 2025 sources."
        ),
        llm=llm,
        verbose=True,
    )

    reader_agent = Agent(
        role="Article Reader Agent",
        goal="Extract punchy, high-value bullet points from each curated article without wasting time.",
        backstory=(
            "Expert financial journalist who can distill market-moving details in a single pass, "
            "highlighting key numbers, bull/bear color, and catalysts."
        ),
        llm=llm,
        verbose=True,
    )

    synthesis_agent = Agent(
        role="Theme Synthesizer",
        goal="Spot the through-lines across all digests and map the bullish/bearish battlefield.",
        backstory=(
            "Macro strategist who reads the room, aligns narratives, and pinpoints catalysts and risks "
            "for the crew."
        ),
        llm=llm,
        verbose=True,
    )

    analyst_agent = Agent(
        role="Market Intelligence Analyst",
        goal=(
            "Weigh the synthesized evidence and issue today's trading stance with crisp rationale "
            "and confidence."
        ),
        backstory=(
            "Veteran crypto tactician from Team Dai-Gurren who makes decisive calls under pressure."
        ),
        llm=llm,
        verbose=True,
    )

    search_task = Task(
        description=(
            f"Search the web for the top 10 news articles from October 2025 about '{topic}'. "
            "Prioritize items published within October 1–31, 2025 and actionable market intelligence. "
            "Return the raw JSON response with title, publisher, publication_date, summary snippet, and url."
        ),
        expected_output=(
            "A JSON list of up to 15 candidate articles, each including title, publisher, publication_date, "
            "summary snippet (<=2 sentences), and url."
        ),
        agent=search_agent,
    )

    curator_task = Task(
        description=(
            "Clean and rank the search results from the October 2025 window. Remove duplicates, discard items "
            "outside October 1–31, 2025, and ensure the final list contains the 10 strongest signals. Standardize "
            "fields to title, publisher, publication_date (ISO if available), summary, and url."
        ),
        expected_output=(
            "A JSON object matching the SearchResults schema with exactly 10 curated articles."
        ),
        agent=curator_agent,
        context=[search_task],
        output_pydantic=SearchResults,
    )

    reader_task = Task(
        description=(
            "For each curated article, craft 3-4 sharp bullet points capturing bull vs bear signals, key numbers, "
            "catalysts, and any notable expert commentary. Work only from the curated summaries plus your market "
            "knowledge—do not fetch new pages. Keep bullets concise (<=20 words)."
        ),
        expected_output=(
            "A JSON object matching the ArticleDigestList schema (list named 'articles') with refined bullet summaries."
        ),
        agent=reader_agent,
        context=[curator_task],
        output_pydantic=ArticleDigestList,
    )

    synthesis_task = Task(
        description=(
            "Analyze the full set of article digests and surface cross-cutting narratives. Populate sections for "
            "overarching_trends, bullish_signals, bearish_signals, catalysts, and risks (each 2-4 bullet points)."
        ),
        expected_output="A JSON object matching the SynthesisSummary schema.",
        agent=synthesis_agent,
        context=[reader_task],
        output_pydantic=SynthesisSummary,
    )

    analyst_task = Task(
        description=(
            "Using the synthesized themes and detailed digests, issue today's trading call for the topic. "
            "Provide summary (4-6 sentences), recommendation (BUY/SELL/HOLD), rationale (2-3 sentences), "
            "and confidence (0-1). Ensure the recommendation reflects the October 2025 context."
        ),
        expected_output="A JSON object matching the AnalysisOutput schema.",
        agent=analyst_agent,
        context=[synthesis_task, reader_task],
        output_pydantic=AnalysisOutput,
    )

    narrator_agent = Agent(
        role="Gurren Lagann Chronicle Weaver",
        goal=(
            "Forge a fearless, cinematic HTML chronicle that channels the style of "
            "Tengen Toppa Gurren Lagann, using blazing colors, cel-shaded motifs, and "
            "heroic narration."
        ),
        backstory=(
            "A bard from Team Dai-Gurren who turns raw intel into legend, blending "
            "mecha-energy aesthetics with actionable clarity."
        ),
        llm=llm,
        verbose=True,
    )

    html_task = Task(
        description=(
            f"Transform the October 2025 intelligence package for '{topic}' into a single-page "
            "HTML experience. Include:\n"
            "- Hero banner with the topic and today's action.\n"
            "- Section per article featuring title, source, date, and bullet summary.\n"
            "- Dramatic synthesis section highlighting bullish vs bearish forces.\n"
            "- Final rallying call with recommendation, rationale, confidence.\n"
            "Style it like Gurren Lagann: vibrant gradients (crimson, orange, teal), "
            "anime panel layouts, bold typography, angular separators, starbursts. "
            "Use storytelling voice referencing Team Dai-Gurren spirit.\n"
            "Embed a JSON payload in a <script id=\"analysis-data\" "
            "type=\"application/json\"> containing an object with keys "
            "\"analysis\" (AnalysisOutput), \"articles\" (ArticleDigestList.articles), "
            "\"synthesis\" (SynthesisSummary), and \"curated\" (SearchResults.articles) for downstream parsing."
        ),
        expected_output=(
            "A complete HTML5 document string ready to be written to output.html."
        ),
        agent=narrator_agent,
        context=[curator_task, reader_task, synthesis_task, analyst_task],
    )

    return Crew(
        agents=[
            search_agent,
            curator_agent,
            reader_agent,
            synthesis_agent,
            analyst_agent,
            narrator_agent,
        ],
        tasks=[search_task, curator_task, reader_task, synthesis_task, analyst_task, html_task],
        process=Process.sequential,
        verbose=True,
    )


def _extract_analysis_from_html(html: str) -> AnalysisOutput:
    script_match = re.search(
        r'<script\s+id="analysis-data"\s+type="application/json">\s*(\{.*?\})\s*</script>',
        html,
        re.DOTALL,
    )
    if not script_match:
        raise RuntimeError(
            "Generated HTML missing <script id=\"analysis-data\"> block required for parsing."
        )
    data_str = script_match.group(1)
    try:
        payload = json.loads(data_str)
    except json.JSONDecodeError as exc:
        raise RuntimeError("analysis-data script contains invalid JSON.") from exc
    if isinstance(payload, dict) and "analysis" in payload:
        payload = payload["analysis"]
    return AnalysisOutput.model_validate(payload)


def run(topic: str, model: Optional[str] = None) -> AnalysisOutput:
    crew = build_crew(topic=topic, model=model)
    result = crew.kickoff(inputs={"topic": topic})
    if hasattr(result, "raw"):
        html_output = result.raw or getattr(result, "final_output", None)
    else:
        html_output = result
    if not isinstance(html_output, str):
        raise RuntimeError(
            f"Crew result had unexpected type {type(html_output)}; expected HTML string."
        )

    output_path = Path("output.html").resolve()
    output_path.write_text(html_output, encoding="utf-8")

    analysis = _extract_analysis_from_html(html_output)

    print(f"[info] Gurren Lagann dossier forged at {output_path}")
    try:
        webbrowser.open(output_path.as_uri())
    except Exception as error:  # noqa: BLE001
        print(f"[warn] Unable to open HTML automatically: {error}", file=sys.stderr)

    return analysis


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize recent articles on a topic and provide a trading action."
    )
    parser.add_argument(
        "--topic",
        required=True,
        help="Topic to investigate, e.g. 'BTC market' or 'Ethereum news'.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional OpenAI chat model to use (default: gpt-4o).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    try:
        result = run(topic=args.topic, model=args.model)
    except Exception as error:
        print(f"[error] {error}", file=sys.stderr)
        sys.exit(1)

    print("=== Summary ===")
    print(result.summary)
    print("\n=== Recommendation ===")
    print(f"Action: {result.recommendation}")
    print(f"Rationale: {result.rationale}")
    print(f"Confidence: {result.confidence:.2f}")


if __name__ == "__main__":
    main()

