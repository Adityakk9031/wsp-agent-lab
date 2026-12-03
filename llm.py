"""One function, ask(), that sends a prompt to an LLM and returns its text answer.

API mode   : set LLM_BASE_URL, LLM_MODEL (and LLM_API_KEY if needed). Any OpenAI-compatible
             server works, e.g. Ollama: LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:14b
MANUAL mode: if LLM_BASE_URL / LLM_MODEL are unset. The prompt is printed and saved to
             out/prompts/<tag>.md. You paste an answer into the terminal and finish with a line
             containing only END (or Ctrl-D). If answers/<tag>.md already exists it is used
             instead, so a pipeline run can be replayed without re-pasting.
"""
from __future__ import annotations

import os
import sys

PROMPT_DIR = os.path.join("out", "prompts")
ANSWER_DIR = "answers"


def mode() -> str:
    if os.environ.get("LLM_BASE_URL") and os.environ.get("LLM_MODEL"):
        return f"api:{os.environ['LLM_MODEL']}"
    return "manual"


def ask(prompt: str, tag: str) -> str:
    os.makedirs(PROMPT_DIR, exist_ok=True)
    with open(os.path.join(PROMPT_DIR, f"{tag}.md"), "w") as f:
        f.write(prompt)

    if mode() != "manual":
        from openai import OpenAI
        client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ.get("LLM_API_KEY") or "none")
        kw = dict(model=os.environ["LLM_MODEL"], temperature=0, messages=[{"role": "user", "content": prompt}])
        try:
            r = client.chat.completions.create(seed=0, **kw)
        except Exception as e:  # some providers (e.g. Gemini's OpenAI endpoint) may reject `seed`
            if "seed" not in str(e).lower():
                raise
            r = client.chat.completions.create(**kw)
        answer = r.choices[0].message.content or ""
        os.makedirs(os.path.join("out", "llm_answers"), exist_ok=True)
        with open(os.path.join("out", "llm_answers", f"{tag}.md"), "w") as f:
            f.write(answer)
        return answer

    cached = os.path.join(ANSWER_DIR, f"{tag}.md")
    if os.path.exists(cached):
        print(f"[llm] manual mode: using saved answer {cached}")
        with open(cached) as f:
            return f.read()

    bar = "=" * 30
    print(f"\n{bar} PROMPT ({tag}) {bar}\n{prompt}\n{bar} END PROMPT {bar}")
    print(f"(also saved to {PROMPT_DIR}/{tag}.md)")
    print("Paste the LLM's answer, then a line with only END (or Ctrl-D):", flush=True)
    lines = []
    for line in sys.stdin:
        if line.strip() == "END":
            break
        lines.append(line)
    answer = "".join(lines).strip()
    if not answer:
        sys.exit(f"[llm] no answer given. Paste one, or save it as {cached} and re-run.")
    os.makedirs(ANSWER_DIR, exist_ok=True)
    with open(cached, "w") as f:
        f.write(answer)
    return answer
