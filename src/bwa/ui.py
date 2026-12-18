from __future__ import annotations

import re
from time import perf_counter

import streamlit as st
from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

from bwa.agent import (
    MAX_TOPIC_LENGTH,
    MAX_NOTES_LENGTH,
    Credentials,
    app,
    blog_zip,
    is_web_url,
    local_credentials,
)

EXAMPLE_TOPIC = "How I’d Explain Self-Attention in Transformers to a Beginner"
EXAMPLE_NOTES = (
    "Explain self-attention in plain language using the sentence ‘The trophy doesn’t fit in the "
    "suitcase because it is too big.’ Explain queries, keys, values, attention weights, and why "
    "the same word can get a different representation in a different sentence. Keep it beginner-friendly "
    "and avoid code. Cite the original Transformer paper or official educational sources. "
    "If adding illustrations, use a simple token-to-token attention diagram with short labels."
)
RESEARCH_SETTINGS = {"Auto": "auto", "Always research": "on", "No web research": "off"}
MODE_LABELS = {"closed_book": "Closed book", "hybrid": "Hybrid", "open_book": "Open book"}
PROGRESS_LABELS = {
    "research": "Web research complete",
    "orchestrator": "Outline ready",
    "merge_content": "Sections assembled",
    "illustrate": "Illustration step complete",
}

HERO_CSS = """
<style>
.block-container { max-width: 920px; padding-top: 3rem; }
[data-testid="stAppDeployButton"] { display: none; }
.bwa-hero { background: linear-gradient(112deg, #162238, #244943);
    border-radius: 18px; padding: 27px 32px; color: #f7faf9; }
.bwa-hero h1 { color: #fff; padding: 0; font-size: clamp(1.6rem, 4vw, 2.35rem); }
.bwa-hero p { color: #d2e5df; margin: 6px 0 0; }
.bwa-flow { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin: 1rem 0; }
.bwa-step { padding: 10px 12px; border: 1px solid #79938c75; border-radius: 10px;
    display: flex; flex-direction: column; font-weight: 650; font-size: .88rem; }
.bwa-step span { font-size: .75rem; font-weight: 500; }
.bwa-step.done { background: #daf3e8; color: #174c38; }
.bwa-step.running { background: #fff0cc; color: #644207; }
@media (max-width: 550px) { .bwa-flow { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .bwa-hero { padding: 20px; } }
</style>
"""


def show_workflow(slot, completed: int = 0, running: bool = False) -> None:
    steps = []
    for index, label in enumerate(("Route topic", "Plan outline", "Write in parallel", "Assemble draft")):
        if index < completed:
            status, style = "Complete", "done"
        elif running and index == completed:
            status, style = "In progress", "running"
        else:
            status, style = "Pending", ""
        steps.append(f'<div class="bwa-step {style}">{label}<span>{status}</span></div>')
    slot.html('<div class="bwa-flow" aria-label="Draft generation steps">' + "".join(steps) + "</div>")


def preview_blog(markdown: str, images: dict[str, bytes]) -> None:
    if not images:
        st.markdown(markdown)
        return
    pattern = r"(?m)^!\[([^\n]*)\]\((images/section-\d+\.png)\)\s*$"
    offset = 0
    for match in re.finditer(pattern, markdown):
        alt, filename = match.groups()
        if filename in images:
            st.markdown(markdown[offset:match.start()])
            st.image(images[filename], caption=alt)
            offset = match.end()
    st.markdown(markdown[offset:])


def run_blog(inputs: dict, credentials: Credentials, workflow) -> None:
    started = perf_counter()
    result = {"evidence": []}
    completed = 0
    show_workflow(workflow, running=True)
    with st.status("Generating your draft", expanded=True) as progress:
        try:
            for update in app.stream(
                inputs, context=credentials, config={"max_concurrency": 4}, stream_mode="updates"
            ):
                for node, payload in update.items():
                    if node == "worker":
                        continue
                    completed = max(completed, {
                        "router": 1, "orchestrator": 2, "merge_content": 3, "finish": 4, "illustrate": 4,
                    }.get(node, 0))
                    show_workflow(workflow, completed, running=True)
                    result.setdefault("warnings", []).extend(payload.get("warnings", []))
                    for key in ("mode", "evidence", "plan", "final", "images"):
                        if key in payload:
                            result[key] = payload[key]
                    if node == "router":
                        st.write(f"Research mode: {MODE_LABELS[payload['mode']]}")
                    if node in PROGRESS_LABELS:
                        st.write(PROGRESS_LABELS[node])
            if not result.get("final"):
                raise RuntimeError("The graph did not return a draft.")
        except AuthenticationError:
            error = "OpenAI rejected the API key. Check the key and try again."
        except RateLimitError:
            error = "OpenAI reported a rate or usage limit. Check your API quota or try again later."
        except APIConnectionError:
            error = "Could not reach OpenAI. Check your connection or try again later."
        except APIStatusError as exc:
            error = f"OpenAI returned HTTP {exc.status_code}. Check API access and try again."
        except Exception:
            error = "The workflow could not finish. Try again with a shorter or more specific topic."
        else:
            result["seconds"] = perf_counter() - started
            st.session_state.result = result
            progress.update(label="Draft ready", state="complete", expanded=False)
            return

        st.error(error)
        show_workflow(workflow, completed)
        progress.update(label="Generation stopped", state="error")


def main() -> None:
    st.set_page_config(
        page_title="BWA | Blog Writing Agent", page_icon=":material/edit_note:", layout="centered"
    )
    st.html(HERO_CSS)
    st.html(
        """
<header class="bwa-hero">
  <h1>BWA · Blog Writing Agent</h1>
  <p>Turn a topic into a technical blog draft with LangGraph.</p>
</header>
"""
    )

    if "topic" not in st.session_state:
        st.session_state.topic = EXAMPLE_TOPIC

    local = local_credentials()

    with st.form("blog_request"):
        topic = st.text_input(
            "Blog topic", placeholder=EXAMPLE_TOPIC, key="topic", max_chars=MAX_TOPIC_LENGTH,
        )
        openai_key = ""
        tavily_key = ""
        with st.expander("Draft settings", expanded=True):
            notes = st.text_area(
                "Notes to include",
                placeholder="Add project details or points you want the draft to cover.",
                value=EXAMPLE_NOTES,
                max_chars=MAX_NOTES_LENGTH,
            )
            audience_col, tone_col = st.columns(2)
            audience = audience_col.text_input(
                "Audience", value="Beginners learning Transformers", max_chars=100
            )
            tone = tone_col.selectbox("Tone", ["Clear and practical", "Casual", "Technical"])
            research = st.selectbox("Web research", list(RESEARCH_SETTINGS), index=1)
            generate_images = st.checkbox(
                "Generate illustrations", value=True, help="Uses the OpenAI image API."
            )
        if local.openai and not local.tavily:
            with st.expander("Optional Tavily key"):
                tavily_key = st.text_input("Tavily API key", type="password", autocomplete="off")
        if not local.openai:
            with st.expander("API keys for live generation"):
                st.caption(
                    "OpenAI can handle writing, research, and illustrations. A Tavily key is optional."
                )
                openai_key = st.text_input("OpenAI API key", type="password", autocomplete="off")
                tavily_key = st.text_input("Tavily API key", type="password", autocomplete="off")
        submitted = st.form_submit_button("Generate draft", type="primary", icon=":material/edit:")

    workflow = st.empty()
    existing = st.session_state.get("result")
    show_workflow(workflow, 4 if existing else 0)

    if submitted:
        use_local_openai = not openai_key.strip()
        credentials = Credentials(
            openai=openai_key.strip() or local.openai,
            tavily=tavily_key.strip() or (local.tavily if use_local_openai else ""),
        )
        if not topic.strip():
            st.warning("Enter a blog topic to get started.")
        elif not credentials.openai:
            st.warning("Add an OpenAI API key under API keys for live generation.")
        else:
            run_blog(
                {
                    "topic": topic.strip(),
                    "notes": notes.strip(),
                    "audience": audience.strip(),
                    "tone": tone,
                    "research_setting": RESEARCH_SETTINGS[research],
                    "generate_images": generate_images,
                },
                credentials, workflow,
            )

    if result := st.session_state.get("result"):
        markdown = result["final"]
        images = result["images"]
        evidence = result["evidence"]
        plan = result.get("plan")
        st.caption(f"{MODE_LABELS[result['mode']]} mode | {result['seconds']:.1f} seconds")
        for warning in result.get("warnings", []):
            st.warning(warning)

        words, sections, sources = st.columns(3)
        words.metric("Words", f"{len(markdown.split()):,}")
        headings = [line[3:] for line in markdown.splitlines() if line.startswith("## ")]
        sections.metric("Sections", len(plan.tasks) if plan else len(headings))
        sources.metric("Web sources", len(evidence))

        preview_tab, outline_tab, sources_tab, export_tab = st.tabs(
            ["Draft", "Outline", "Sources", "Export"]
        )
        with preview_tab:
            preview_blog(markdown, images)
        with outline_tab:
            if plan:
                st.text(f"{plan.audience} | {plan.tone}")
                for task in plan.tasks:
                    with st.expander(f"{task.id}. {task.title} ({task.target_words} words)"):
                        st.text(task.goal)
                        for bullet in task.bullets:
                            st.text(f"- {bullet}")
            else:
                for heading in headings:
                    st.text(heading)
        with sources_tab:
            if evidence:
                for source in evidence:
                    if is_web_url(source.url):
                        st.link_button(source.title, source.url)
                    if source.published_at:
                        st.caption(source.published_at)
                    st.text(source.snippet)
            elif result.get("mode") == "closed_book":
                st.info("This draft did not use live web research.")
            else:
                st.info("No web sources were available for this draft.")
        with export_tab:
            if images:
                st.download_button(
                    "Download Markdown and images", blog_zip(markdown, images),
                    file_name="blog.zip", mime="application/zip", on_click="ignore",
                )
            st.download_button(
                "Download Markdown", markdown, file_name="blog.md", mime="text/markdown",
                on_click="ignore",
            )
            st.code(markdown, language="markdown", wrap_lines=True)


if __name__ == "__main__":
    main()
