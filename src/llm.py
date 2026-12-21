import re
from src.rag import retrieve

MIN_SCORE = 0.25


def build_prompt(query, chunks, history=None):
    static_text = open("prompts/system_prompt.md", encoding="utf-8").read()
    sections = {}
    current = None
    for line in static_text.splitlines():
        if line.startswith(("Goal:", "Constraint:", "Format:", "Example:")):
            current = line.split(":", 1)[0]
            sections[current] = [line]
        elif current is not None:
            sections[current].append(line)

    if not chunks:
        context_lines = ["Context:", "INSUFFICIENT CONTEXT: No relevant policy found."]
    else:
        context_lines = ["Context:"]
        for c in chunks:
            cid = c["id"] if isinstance(c, dict) else c[0]
            ctext = c["text"] if isinstance(c, dict) else c[1]
            tag = cid if str(cid).startswith("[") else f"[{cid}]"
            context_lines.append(f"{tag} {ctext}")

    if history:
        context_lines.append("History:")
        for turn in history:
            context_lines.append(f"- {turn}")

    return "\n\n".join([
        "\n".join(sections["Goal"]),
        "\n".join(context_lines),
        "\n".join(sections["Constraint"]),
        "\n".join(sections["Format"]),
        "\n".join(sections["Example"]),
        f"Question: {query}",
    ])


def mock_llm(prompt):
    match = re.search(r"^Context:\n(.*?)(?=\nConstraint:|\Z)", prompt, flags=re.MULTILINE | re.DOTALL)
    context_block = match.group(1).strip() if match else ""
    if not context_block or "INSUFFICIENT CONTEXT" in context_block:
        return "No policy found for this question."

    chunks = re.findall(
        r"\[([A-Za-z0-9_]+)\]\s*(.+?)(?=\n\[[A-Za-z0-9_]+\]|\nHistory:|\Z)",
        context_block,
        flags=re.DOTALL,
    )
    if not chunks:
        return "No policy found for this question."

    tag, text = chunks[0]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("## ")]
    body = " ".join(lines) if lines else text.strip()
    words = body.split()
    if len(words) > 75:
        body = " ".join(words[:75])
    return f"{body} [{tag}]"


def answer(query):
    chunks = retrieve(query, k=3)
    if not chunks or chunks[0]["score"] < MIN_SCORE:
        prompt = build_prompt(query, [], None)
    else:
        prompt = build_prompt(query, chunks, None)
    return mock_llm(prompt)
