# AlphaQuery Demo Log

This demo log records representative inputs, expected system behaviour and the reason each case is useful for validating the AlphaQuery RAG system. The same questions are included in `data/evaluation/gold_set.json` and can be evaluated with `make eval`.

## Demo 1: Simple fact retrieval

**Input:** What is Fidelity's base case for 2024?

**Expected behaviour:** The system should retrieve Fidelity International's 2024 outlook and answer that Fidelity's base case is a cyclical recession, with page-level citations.

**Output:** Based on the retrieved context, Fidelity's base case for 2024 is a cyclical recession [Source 1, p. 5]. This recession is expected to be moderate, followed by a return to growth in late 2024 or early 2025 [Source 2, p. 9]. Inflation is expected to be sticky for a period before returning to target, with interest rates staying higher for longer, followed by central banks pivoting to cut rates [Source 2, p. 9].

Citations
[Fidelity International Outlook 2024, p. 5]
[Fidelity International Outlook 2024, p. 9]
[Vanguard Outlook 2024, p. 10]

**Why it matters:** This checks whether the system can answer a direct factual question from the correct source rather than relying on generic macroeconomic knowledge.

## Demo 2: Exact-term retrieval

**Input:** What does Vanguard mean by a return to sound money?

**Expected behaviour:** The enhanced retriever should favour Vanguard chunks containing the exact phrase `sound money` while still allowing semantic retrieval for related wording about higher real rates and long-term return assumptions.

**Output:** According to the retrieved context, Vanguard defines a return to sound money as a structural shift to a higher interest rate environment, driven by demographics, long-term productivity growth, and higher structural fiscal deficits [Source 2, p. 3]. This shift is expected to last for years, beyond the next business cycle, and is considered the single most important financial development since the GFC [Source 2, p. 3].

In this environment, sound money refers to the persistence of positive real interest rates, which provides a solid foundation for long-term risk-adjusted returns [Source 3, p. 1]. Vanguard anticipates that rates over the next decade will be higher on average than they were over the last decade, with profound implications for households, businesses, and governments [Source 4, p. 8].

For households, a return to sound money will make saving more attractive, encouraging prudent consumption behavior and reducing purchases of speculative, higher-risk retail investments, such as cryptocurrency [Source 4, p. 8]. For businesses, higher borrowing costs will ensure that they prioritize capital allocation and focus on essential investments [Source 4, p. 8].

Overall, Vanguard views a return to sound money as a positive development that will lead to more balanced return outcomes for diversified investors and encourage prudent financial behavior [Source 3, p. 1].

Citations
[Vanguard Outlook 2024, p. 20]
[Vanguard Outlook 2024, p. 3]
[Vanguard Outlook 2024, p. 1]
[Vanguard Outlook 2024, p. 8]

**Why it matters:** This demonstrates the value of hybrid retrieval. Dense retrieval is useful for paraphrase, while BM25 improves retrieval for domain-specific phrases.

## Demo 3: Cross-document comparison

**Input:** Which managers discuss higher-for-longer interest rates?

**Output:** Based on the retrieved context, the managers discussing higher-for-longer interest rates are:

Henk-Jan Rikkerink, Global Head of Solutions and Multi Asset Fixed income at Fidelity International, who mentions "higher-for-longer rates environment" [Source 1, p. 15].
Fidelity International, which states that "Rates stay high... No landing: higher-for-longer rates with sticky inflation" [Source 3, p. 22].
Fidelity International, which also mentions "Higher for (even) longer interest rates" and its implications [Source 4, p. 23].
Note that Vanguard Outlook 2024 [Source 2] discusses the impact of higher interest rates, but does not explicitly mention a "higher-for-longer interest rates environment" or a specific manager discussing it.

Citations
[Fidelity International Outlook 2024, p. 15]
[Vanguard Outlook 2024, p. 17]
[Fidelity International Outlook 2024, p. 22]
[Fidelity International Outlook 2024, p. 23]

**Expected behaviour:** The answer should compare evidence across multiple investment outlook reports and cite each supporting document/page rather than giving a generic market commentary.

**Why it matters:** This checks synthesis across documents and verifies that the model is grounding claims in retrieved context.

## Demo 4: Ambiguous wording

**Input:** What do the reports say about recession risk?

**Expected behaviour:** The system should retrieve relevant recession-risk passages and make clear which publisher is making each claim.

**Output:** Based on the retrieved context, the reports suggest that there is a risk of recession in 2024.

[Source 1] Fidelity International Outlook 2024, page 3 mentions that "remarkable changes across economies and markets, combined with a year of political uncertainty, make forecasting unusually difficult in 2024." This implies that there are potential risks and uncertainties that could lead to a recession.

[Source 2] BlackRock 2024 Global Outlook, page 5 states that "we think this leads to a wider dispersion of views" and that "analyst estimates of future S&P 500 equity earnings are more dispersed now than before the pandemic, according to LSEG data." This suggests that there is a higher level of uncertainty and risk in the market, which could contribute to a recession.

[Source 4] Fidelity International Outlook 2024, page 11 explicitly mentions that "a cyclical recession demands a conservative approach to credit selection to avoid over-leveraged firms, and a focus on companies where we can have a direct influence over the structure and documentation of deals." This implies that the authors believe a recession is possible and are advising a cautious approach to investing.

Overall, while the reports do not explicitly state that a recession is certain, they do suggest that there are risks and uncertainties that could lead to a recession in 2024.

Citations
[Fidelity International Outlook 2024, p. 3]
[BlackRock 2024 Global Outlook, p. 5]
[BlackRock 2024 Global Outlook, p. 10]
[Fidelity International Outlook 2024, p. 11]

**Why it matters:** Ambiguous financial questions can retrieve broad macroeconomic text. The enhanced retriever and grounded prompt should reduce unsupported generalisation.

## Demo 5: Insufficient evidence behaviour

**Input:** What do these reports say about 2026 market events?

**Expected behaviour:** The assistant should state that the provided 2024 outlook documents do not contain enough evidence to answer confidently unless relevant 2026 documents are added.

**Output:** Based on the retrieved context, here are the findings related to 2026 market events:

Unfortunately, there is no mention of 2026 market events in the provided documents. The documents only discuss market events and outlooks for 2024.

However, there are some general insights and predictions for 2024 that might be relevant:

The economy is expected to deliver surprises, and investors are nervous about the next stage of the cycle, which may bring more volatility [Source 3, Fidelity International Outlook 2024, page 5].
Interest rates are expected to peak soon, and growth will stall [Source 3, Fidelity International Outlook 2024, page 5].
There is a renewed interest in fiscal policy, and markets will start to exert a greater price for government spending [Source 4, Fidelity International Outlook 2024, page 3].
There are four potential scenarios for 2024, each with its own probability, including a cyclical recession, which could be beneficial for property investment [Source 2, Fidelity International Outlook 2024, page 12].
I could not find enough evidence in the provided documents to answer confidently about 2026 market events.

Citations
[BlackRock 2024 Global Outlook, p. 10]
[Fidelity International Outlook 2024, p. 12]
[Fidelity International Outlook 2024, p. 5]
[Fidelity International Outlook 2024, p. 3]

**Why it matters:** This checks that AlphaQuery behaves like a grounded RAG system rather than an unrestricted chatbot.
