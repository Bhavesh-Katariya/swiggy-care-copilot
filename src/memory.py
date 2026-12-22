import re
from src.rag import _MODEL, cosine_sim

MAX_CONTEXT_TOKENS = 150


class Memory:
    """Stores conversation buffer, key facts, and vector memory for a session."""

    def __init__(self):
        self.buffer = []
        self.facts = {}
        self.vector_memory = []

    def add_turn(self, role, text):
        self.buffer.append({"role": role, "text": text})
        if role == "user":
            name_match = re.search(r"I am ([A-Z][a-z]+)", text)
            if not name_match:
                name_match = re.search(r"My name is ([A-Z][a-z]+)", text)
            if name_match:
                self.facts["name"] = name_match.group(1)

            city_match = re.search(r"from ([A-Z][a-z]+)", text)
            if city_match:
                self.facts["city"] = city_match.group(1)

            order_match = re.search(r"\bORD\d{6}\b", text)
            if order_match:
                self.facts["last_order_id"] = order_match.group(0)

            turn_num = len(self.vector_memory) + 1
            vec = _MODEL.encode([text])[0]
            self.vector_memory.append({"turn": turn_num, "text": text, "vector": vec})

    def recall(self, query, k=2):
        if len(self.vector_memory) == 0:
            return []

        q_vec = _MODEL.encode([query])[0]
        scored = []
        for item in self.vector_memory:
            score = cosine_sim(q_vec, item["vector"])
            scored.append({"turn": item["turn"], "text": item["text"], "score": score})

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self):
        selected = []
        total_tokens = 0
        for turn in reversed(self.buffer):
            tokens = len(turn["text"].split())
            if total_tokens + tokens > MAX_CONTEXT_TOKENS:
                break
            selected.append(turn)
            total_tokens += tokens
        selected.reverse()
        return selected
