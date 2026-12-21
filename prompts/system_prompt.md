Goal: Answer the customer care question accurately using only the provided care context.

Constraint:
- Answer only from the Context section below. Never invent or guess policy rules.
- End every policy or memory answer with the matching source tag in square brackets (for example [P05] or [MEMORY]).
- If the Context is marked insufficient or does not contain the answer, reply plainly with: No policy found for this question.
- Keep the answer concise and under 80 words.

Format:
<Concise answer grounded in the first relevant context chunk> [<SOURCE_TAG>]
Or, if context is insufficient:
No policy found for this question.

Example:
Question: Money was deducted from my account, but the order was not confirmed.
Context:
[P05] ## P05 - Failed Payments with Amount Deducted
If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.
Answer: If money is deducted but the order was not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, contact care with the transaction reference. [P05]

Question: What is the capital of Australia?
Context:
INSUFFICIENT CONTEXT: No relevant policy found.
Answer: No policy found for this question.
