# Part E: Care Agent Report

## 1. Explicit Tool-Selection Rule Table

`run_agent(message, session)` validates input first and then picks a branch from the following priority-ordered rule table in `src/agent.py`:

| Priority | Condition | Tools Called | Response Behaviour |
|---|---|---|---|
| 1 | Empty or whitespace-only message | None | Polite refusal asking for a message |
| 2 | Order ID found (`ORD\d+`) that does not match `ORD\d{6}` | None | Polite refusal asking for `ORD` + 6 digits |
| 3 | Well-formed `ORD\d{6}` in message, OR lateness/compensation words (`late`, `delay`, `compensation`) with a remembered `last_order_id` | `get_order_details`; if found, also `check_delay_compensation` and `predict_refund_risk` | If `get_order_details` returns `error`, stop immediately and refuse politely; otherwise summarize order delay, `P01` INR amount, and refund risk `[P01]` |
| 4 | Active session and recall words (`earlier`, `what did i ask`) | None | Answer from vector memory (`session.recall`) tagged `[MEMORY]` |
| 5 | Active session and key-fact words (`remind me`, `my name`, `which order`) | None | Answer from `session.facts.get(...)` tagged `[MEMORY]` |
| 6 | Customer introduction (`i am ` or `my name is `) without `?` | None | Greet politely using key facts tagged `[MEMORY]` |
| 7 | All other care/policy questions (classified via `classify_ticket`) | `search_policy` | Pass top policy chunks to `build_prompt` if top score `>= MIN_SCORE` (`0.25`), else refuse with `No policy found for this question.` |

---

## 2. Validation Behaviour (Three Invalid-Input Cases)

Tested with fresh `Memory()` sessions:

1. **Malformed order ID (`"Where is ORD00026?"`)**
   - Tools called: `[]` (no tool called)
   - Answer: `Sorry, 'ORD00026' is not a valid order ID. Use ORD followed by 6 digits.`
2. **Empty / whitespace-only message (`"   "`)**
   - Tools called: `[]` (no tool called)
   - Answer: `Please enter a message or question so I can help you.`
3. **Unknown well-formed order ID (`"ORD999999 never reached me"`)**
   - Tools called: `['get_order_details']` (called once; observation: `{'error': "Order 'ORD999999' not found."}`; no other tool called)
   - Answer: `Sorry, order ORD999999 was not found. Please check the order ID.`

---

## 3. Scripted 12-Turn Session

Run in one `Memory()` session with `MAX_CONTEXT_TOKENS = 150`. Buffer view tokens (`history_for_prompt()`) never exceeded 150, and older turns started dropping from the buffer view at Turn 5 (`total_tok = 164`).

| Turn | User Text | Answer | Tools Called | Buffer View Tokens (Total) | Older Turns Dropped | Recalled Turns (before turn) |
|---|---|---|---|---|---|---|
| 1 | Hi, I am Aarav from Pune. | Hello Aarav from Pune! How can I help you today? [MEMORY] | None | 17 (17) | No | None |
| 2 | My order ORD000266 was very late. | Order ORD000266 (promised 30 min, actual 134 min, delay 104 min) has compensation INR 100 under policy P01. Refund risk is 0.7519. [P01] | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 46 (46) | No | Turn 1 (0.1524) |
| 3 | Will I get any compensation for it? | Order ORD000266 (promised 30 min, actual 134 min, delay 104 min) has compensation INR 100 under policy P01. Refund risk is 0.7519. [P01] | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 76 (76) | No | Turn 2 (0.1132), Turn 1 (0.0451) |
| 4 | Also what is the refund timeline for UPI? | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | `search_policy` | 129 (129) | No | Turn 2 (0.2707), Turn 3 (0.2178) |
| 5 | Can I use two promo codes next time? | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | `search_policy` | 147 (164) | Yes | Turn 2 (0.2399), Turn 3 (0.1533) |
| 6 | How do I change my registered mobile number? | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | `search_policy` | 130 (206) | Yes | Turn 5 (0.2203), Turn 2 (0.1347) |
| 7 | Do Gold members get free delivery? | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | `search_policy` | 115 (244) | Yes | Turn 2 (0.1921), Turn 3 (0.1879) |
| 8 | The app freezes on the cart page. | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | `search_policy` | 148 (285) | Yes | Turn 2 (0.1882), Turn 7 (0.1296) |
| 9 | What is the cancellation fee after the restaurant accepts? | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | `search_policy` | 131 (337) | Yes | Turn 4 (0.3241), Turn 7 (0.3065) |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | `search_policy` | 134 (378) | Yes | Turn 7 (0.4200), Turn 9 (0.2303) |
| 11 | Remind me which order I complained about and what is my name? | Your name is Aarav, your city is Pune, and the order you mentioned is ORD000266. [MEMORY] | None | 121 (406) | Yes | Turn 2 (0.4922), Turn 3 (0.1880) |
| 12 | What did I ask earlier about changing my number? | In turn 6 (similarity 0.5552), you asked: How do I change my registered mobile number? [MEMORY] | None | 146 (431) | Yes | Turn 6 (0.5552), Turn 11 (0.3059) |

Memory components used for key turns:
- **Turn 3:** **Key facts dictionary (`session.facts`)** supplied `last_order_id = "ORD000266"` when no order ID appeared in the message, producing delay `104` minutes and compensation `INR 100`.
- **Turn 11:** **Key facts dictionary (`session.facts`)** supplied `name = "Aarav"`, `city = "Pune"`, and `last_order_id = "ORD000266"` after older turns had already been dropped from the 150-token buffer view (`view = 121`, `total = 406`).
- **Turn 12:** **Vector memory (`session.recall(query, k=2)`)** retrieved **Turn 6** (`"How do I change my registered mobile number?"`) with cosine similarity **0.5552**.

---

## 4. Scenario Evaluation (Eight Single-Message Scenarios)

Each scenario ran in a fresh `Memory()` session:

| # | Message | Tools Called | Delay (min) | Compensation (INR) | Answer Summary | Matches Expected |
|---|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 104 | 100 | `delay 104 min`, `INR 100`, `[P01]`, risk `0.7519` | Yes |
| 2 | Order ORD000047 arrived late | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 58 | 50 | `delay 58 min`, `INR 50`, `[P01]`, risk `0.4619` | Yes |
| 3 | ORD000009 reached after a long wait | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 30 | 50 | `delay 30 min`, `INR 50`, `[P01]`, risk `0.2938` | Yes |
| 4 | ORD000001 was a bit late | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 29 | 0 | `delay 29 min`, `INR 0`, `[P01]`, risk `0.2052` | Yes |
| 5 | ORD000002 was fine, just checking the status | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 8 | 0 | `delay 8 min`, `INR 0`, `[P01]`, risk `0.089` | Yes |
| 6 | ORD999999 never reached me | `get_order_details` | N/A | N/A | Not-found error handled; polite refusal; no other tool called | Yes |
| 7 | Where is ORD00026? | None | N/A | N/A | Malformed ID rejected politely; no tool called | Yes |
| 8 | How long does a card refund take? | `search_policy` | N/A | N/A | Card refund timeline 5 to 7 business days `[P02]` | Yes |

---

## 5. Single Agent or Several

A single agent fits this project because our task has only four lightweight tools, one linear four-stage loop, and fast deterministic execution on a single user message.
All turns share one session memory object without needing inter-agent messaging overhead.
We would split into several agents if the operation added external side-effect APIs (such as payment reversals), long human-approval workflows, or independent team scaling per workflow.
If split, we would divide work into a **Triage Agent**, an **Order & Risk Agent**, a **Policy RAG Agent**, and an **Escalation Agent**.
The **Triage Agent** cleans text, extracts order IDs, classifies intent, and hands off `(category, order_id, customer_facts)` to the specialist agents.
The **Order & Risk Agent** runs order lookups, `P01` delay compensation checks, and `model_v2` risk scoring, handing `(order_details, compensation_inr, risk_score)` forward.
The **Policy RAG Agent** searches `policies.md` and returns cited policy chunks, while the **Escalation Agent** handles high-risk or >48-hour cases using the combined case summary and customer history.
