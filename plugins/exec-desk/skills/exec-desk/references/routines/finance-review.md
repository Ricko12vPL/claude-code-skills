# Routine: monthly finance review

One page on money, or on hours and compute for a project without revenue. Numbers with sources, or the statement that the number is not available. Never an estimate presented as a figure.

1. Read `role_focus.cfo` and `data_sources` in the profile to see what this project measures: revenue and burn, or a budget of hours and compute.
2. Collect last month's actuals from the sources that are reachable: the payments connector, the accounting export or `.exec/finance/` if the operator keeps figures there, cloud and API bills. Record where each figure came from.
3. Calculate with `finance.py`, never by hand: `runway` when cash and burn are known, `unit` for unit economics, `breakeven` where it applies. Quote the command with its inputs next to each result.
4. Compare with the previous file in `.exec/briefs/` that ends in `-finance-review.md`: what moved, by how much, and whether the move was expected.
5. Write the brief: the figures and their sources; what changed since last month; what cannot be seen and who can supply it; at most three things the operator may want to decide, each as a question, not a recommendation to spend.
6. If no financial data is reachable at all, write no figures. File one `note` listing the inputs that are missing and the simplest way to supply each, and say so in the final message.
7. A question that is a real decision (cut a cost, change a price, extend runway) goes to the inbox as a `note` that suggests asking the desk; do not run the decision loop in a routine.
