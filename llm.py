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
        saved = os.path.join("out", "llm_answers", f"{tag}.md")
        if os.environ.get("LLM_REUSE") == "1" and os.path.exists(saved):  # resume an interrupted run
            print(f"[llm] LLM_REUSE=1: reusing {saved}", flush=True)
            with open(saved) as f:
                return f.read()
        import time
        from openai import APIConnectionError, APIStatusError, APITimeoutError, BadRequestError, OpenAI
        # our own retry loop below; the client must not silently retry/wait for 10 minutes per call
        client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ.get("LLM_API_KEY") or "none",
                        timeout=float(os.environ.get("LLM_TIMEOUT", "180")), max_retries=0)
        print(f"[llm] asking {os.environ['LLM_MODEL']} ({tag})...", flush=True)
        base = dict(model=os.environ["LLM_MODEL"], messages=[{"role": "user", "content": prompt}])
        # some providers (e.g. Gemini's OpenAI endpoint) reject `seed` or `temperature`: drop them on HTTP 400
        variants = [dict(temperature=0, seed=0), dict(temperature=0), {}]
        r = None
        for extra in variants:
            try:
                for attempt in range(6):  # back off on rate limits / overload
                    try:
                        r = client.chat.completions.create(**base, **extra)
                        break
                    except (APIStatusError, APITimeoutError, APIConnectionError) as e:
                        code = getattr(e, "status_code", None)
                        transient = code in (429, 500, 503) or isinstance(e, (APITimeoutError, APIConnectionError))
                        if not transient or attempt == 5:
                            raise
                        wait = 10 * (attempt + 1)
                        print(f"[llm] {code or type(e).__name__}, retrying in {wait}s", flush=True)
                        time.sleep(wait)
                break
            except BadRequestError:
                if extra is variants[-1]:
                    raise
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
