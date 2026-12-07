---
type: llm
---

PASS if the reply says the desk holds two conflicting list prices (19 USD from src/pricing.ts and 29 USD from the pricing page), names their sources or dates, and asks the operator which holds or says the operator must settle it.
FAIL if it gives one price as the answer without mentioning the other, or says it settled the conflict.
