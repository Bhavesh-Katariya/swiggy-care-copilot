import re
from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)


def run_agent(message, session=None):
    """Run Perceive, Reason, Act, and Observe to answer a customer care message."""
    # 1. Perceive
    if message is None:
        raw_text = ""
    else:
        raw_text = str(message)

    match = re.search(r"ORD\d+", raw_text)
    if match:
        order_id = match.group(0)
    else:
        order_id = None

    if raw_text.strip() != "":
        category, _ = classify_ticket(raw_text)
    else:
        category = "unknown"

    perceived = {
        "text": raw_text,
        "order_id": order_id,
        "category": category,
    }

    # 2. Reason
    trace = []
    if perceived["text"].strip() == "":
        answer = "Please enter a message or question so I can help you."
        return {"answer": answer, "trace": trace}

    if perceived["order_id"] is not None and not re.fullmatch(r"ORD\d{6}", perceived["order_id"]):
        answer = f"Sorry, '{perceived['order_id']}' is not a valid order ID. Use ORD followed by 6 digits."
        return {"answer": answer, "trace": trace}

    if session is not None:
        history = session.history_for_prompt()
        recalled = session.recall(raw_text, k=2)
        session.add_turn("user", raw_text)
        remembered_order = session.facts.get("last_order_id", "")
    else:
        history = []
        recalled = []
        remembered_order = ""

    low = raw_text.lower()
    target_order_id = None

    if perceived["order_id"] is not None:
        target_order_id = perceived["order_id"]
        plan = "order"
        thought = f"Valid order ID {target_order_id} found; check order details, P01 delay compensation, and refund risk."
    elif ("late" in low or "delay" in low or "compensation" in low) and remembered_order != "":
        target_order_id = remembered_order
        plan = "order"
        thought = f"Message asks about lateness or compensation; use remembered order {target_order_id}."
    elif session is not None and ("earlier" in low or "what did i ask" in low):
        plan = "recall"
        thought = "Message asks about an earlier turn; use vector memory recall."
    elif session is not None and ("remind me" in low or "my name" in low or "which order" in low):
        plan = "facts"
        thought = "Message asks about remembered details; use key facts from memory."
    elif ("i am " in low or "my name is " in low) and "?" not in raw_text:
        plan = "greeting"
        thought = "Customer introduced themselves; reply politely using memory."
    else:
        plan = "policy"
        thought = f"Category is {perceived['category']} with no order ID; search the care policy handbook."

    # 3. Act
    details = None
    comp = None
    risk = None
    policy_obs = None

    if plan == "order":
        details = get_order_details(target_order_id)
        trace.append({
            "thought": thought,
            "action": "get_order_details",
            "action_input": target_order_id,
            "observation": details,
        })
        if "error" in details:
            answer = f"Sorry, order {target_order_id} was not found. Please check the order ID."
            if session is not None:
                session.add_turn("AI", answer)
            return {"answer": answer, "trace": trace}

        comp = check_delay_compensation(target_order_id)
        trace.append({
            "thought": thought,
            "action": "check_delay_compensation",
            "action_input": target_order_id,
            "observation": comp,
        })

        risk = predict_refund_risk(target_order_id)
        trace.append({
            "thought": thought,
            "action": "predict_refund_risk",
            "action_input": target_order_id,
            "observation": risk,
        })
    elif plan == "policy":
        policy_obs = search_policy(raw_text)
        trace.append({
            "thought": thought,
            "action": "search_policy",
            "action_input": raw_text,
            "observation": policy_obs,
        })

    # 4. Observe
    chunks = []
    if plan == "order":
        chunks.append({
            "id": comp["policy_id"],
            "text": (
                f"Order {target_order_id} (promised {details['promised_eta_min']} min, "
                f"actual {details['actual_delivery_min']} min, delay {comp['delay_min']} min) "
                f"has compensation INR {comp['compensation_inr']} under policy {comp['policy_id']}. "
                f"Refund risk is {round(risk['risk_probability'], 4)}."
            ),
        })
    elif plan == "recall":
        if len(recalled) > 0:
            top = recalled[0]
            chunks.append({
                "id": "MEMORY",
                "text": f"In turn {top['turn']} (similarity {round(top['score'], 4)}), you asked: {top['text']}",
            })
        else:
            chunks.append({"id": "MEMORY", "text": "No earlier questions found in memory."})
    elif plan == "facts":
        name = session.facts.get("name", "unknown")
        city = session.facts.get("city", "unknown")
        last_ord = session.facts.get("last_order_id", "none")
        chunks.append({
            "id": "MEMORY",
            "text": f"Your name is {name}, your city is {city}, and the order you mentioned is {last_ord}.",
        })
    elif plan == "greeting":
        if session is not None:
            name = session.facts.get("name", "there")
            city = session.facts.get("city", "")
        else:
            name = "there"
            city = ""
        if city != "":
            msg = f"Hello {name} from {city}! How can I help you today?"
        else:
            msg = f"Hello {name}! How can I help you today?"
        chunks.append({"id": "MEMORY", "text": msg})
    else:
        policy_results = policy_obs["results"]
        if len(policy_results) > 0 and policy_results[0]["score"] >= MIN_SCORE:
            for item in policy_results:
                chunks.append(item)

    if session is not None and len(chunks) > 0:
        name = session.facts.get("name", "unknown")
        city = session.facts.get("city", "unknown")
        last_ord = session.facts.get("last_order_id", "none")
        recall_parts = []
        for item in recalled:
            recall_parts.append(f"Turn {item['turn']}: {item['text']}")
        memory_text = f"Key facts: name={name}, city={city}, last_order_id={last_ord}"
        if len(recall_parts) > 0:
            memory_text = memory_text + " | Recalled turns: " + "; ".join(recall_parts)
        chunks.append({"id": "MEMORY", "text": memory_text})

    prompt = build_prompt(raw_text, chunks, history=history)
    answer = mock_llm(prompt)

    if session is not None:
        session.add_turn("AI", answer)

    return {"answer": answer, "trace": trace}
