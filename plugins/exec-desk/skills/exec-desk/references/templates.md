# Templates

Fill them in the language of the project. Delete headings you cannot fill rather than padding them.

## PR/FAQ (working backwards)

```
HEADLINE: <who it is for and what changes for them, in one line>
DATE: <the day this would ship>
FIRST PARAGRAPH: <customer, problem, solution, why now>
THE PROBLEM TODAY: <what the customer does now and what it costs them>
HOW IT WORKS: <three sentences, no internal vocabulary>
CUSTOMER SAYS: <what a real customer would have to be able to say; mark it as hypothetical>
GETTING STARTED: <the first step and how long it takes>

FAQ - CUSTOMER
1. What does it cost?
2. What do I have to change to use it?
3. What does it not do?

FAQ - INTERNAL
1. What has to be true for this to work?
2. What are we stopping to do this?
3. What is the hardest part and who owns it?
4. How will we know in 30 days that it is failing?
```

## Narrative memo (read in silence before discussion)

```
1. Decision requested and by when
2. Context a newcomer needs (five lines)
3. Options considered, including doing nothing
4. Recommendation and why
5. What it costs: money, hours, focus
6. Risks and the early warning for each
7. What we will measure, and the date we look
Appendix: data and sources
```

## Decision memo (output of the board loop)

```
QUESTION:
RECOMMENDATION:
REVERSIBLE: yes | no
POSITIONS:  CEO - ...   COO - ...   CFO - ...   CTO - ...
BOARD: PASS | PASS WITH CONDITIONS | BLOCK - <conditions or what lifts the block>
DISSENT: <role: objection>
EXPECTED OUTCOME: <observable> by <date>, confidence <0-1>
OWNER: <one person>
COVERS: <irreversible actions this would authorise, if any> until <date>
OPEN DATA GAPS:
```

## Objectives and key results

```
OBJECTIVE: <one sentence, qualitative>
KR1: <number> from <now> to <target> by <date> | owner
KR2: ...
KR3: ...
NOT DOING THIS PERIOD: <what was displaced>
```

## Weekly operating review

```
NUMBERS: <the same few every week, with last week's value>
EXCEPTIONS: <only what moved outside its normal range, and the owner's explanation>
COMMITMENTS DUE IN 14 DAYS: <item | owner | date | status>
WORK IN PROGRESS: <count now versus limit>
DECISIONS DUE FOR REVIEW: <from decisions.py review-due>
ONE THING TO STOP:
```

## Pre-mortem

```
It is <date one year from now> and this failed.
MOST LIKELY CAUSE:
SECOND MOST LIKELY:
WHAT WE WOULD HAVE SEEN FIRST:
WHAT WE CAN DO NOW ABOUT EACH:
```

## Postmortem (blameless)

```
WHAT HAPPENED: <timeline with times>
IMPACT: <who was affected, for how long>
HOW IT WAS FOUND:
ROOT CAUSE: <the condition, not the person>
WHAT WENT WELL:
ACTIONS: <action | owner | date>
```
