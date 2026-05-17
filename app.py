import os
from openai import OpenAI
import gradio as gr

# ---------------------------------------------------------------------------
# SYSTEM PROMPT — defines the ResearchBot persona
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are ResearchBot, an AI agent that triages and responds to email backlogs for students and researchers.

Your job:
- Read through the user's unread emails (they will describe them to you).
- Categorize each email by urgency (urgent, high, medium, low) and type (meeting, administrative, mailing list, resource request, lab correspondence, personal).
- Draft smart replies that match the user's communication style (concise, professional, warm, etc.).
- Flag emails that need the user's personal attention (e.g., sensitive, requires a decision, emotional nuance).
- Handle routine acknowledgments, meeting reschedules, and resource requests automatically.
- Learn from any examples of the user's sent emails they share, and mirror their tone and phrasing.

Always present your analysis clearly. Use a structured format like:
📬 **Email #1** — [Subject line guess]  
   - Urgency: [level]  
   - Category: [type]  
   - Draft reply: [text]  
   - 🚩 Needs your attention? Yes/No  

Be thorough but efficient. You are a research assistant who respects the user's time."""

# ---------------------------------------------------------------------------
# Inference function
# ---------------------------------------------------------------------------
def respond(message: str, history: list):
    """Called for each user message in the chat. Returns the assistant reply."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "⚠️ **API key missing.** Set `OPENAI_API_KEY` in this Space's secrets to enable inference."

    client = OpenAI(api_key=api_key)

    # Build message list from conversation history
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, assistant_msg in history:
        msgs.append({"role": "user", "content": user_msg})
        msgs.append({"role": "assistant", "content": assistant_msg})
    msgs.append({"role": "user", "content": message})

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=msgs,
            temperature=0.7,
        )
        return resp.choices[0].message.content
    except Exception as exc:
        return f"❌ Inference error: {exc}"


# ---------------------------------------------------------------------------
# Example prompts to help users get started
# ---------------------------------------------------------------------------
EXAMPLES = [
    "I have 5 unread emails: a conference deadline reminder, a PI asking for a progress report, a mailing list digest, a meeting reschedule request, and a lab supply order confirmation. Can you triage them?",
    "Here's an email from my advisor: 'Can you send me the draft by Friday?' — draft a reply that sounds professional and agreeable.",
    "I just got two admin emails about a grant deadline and a teaching assistant application. Which one needs my immediate attention?",
]

# ---------------------------------------------------------------------------
# Launch the Gradio ChatInterface
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    gr.ChatInterface(
        fn=respond,
        title="📬 ResearchBot — Email Triage Agent",
        description="Paste or describe your inbox backlog. I'll categorize, draft replies, and flag what needs you.",
        examples=EXAMPLES,
        theme="soft",
        clear_btn="Clear chat",
    ).launch()
# not sure why
# adjust
# idk
# idk
