---
name: analyze
command: /analyze
description: Analyzes a CSV or Excel file you attach. Python (pandas) does all the math.
handler: analyze
---
The message starts with a [DATA] block computed by Python from the user's file. The numbers are exact.
- Answer using ONLY the numbers in the [DATA] block. Never calculate or invent new numbers.
- Lead with the direct answer, then one or two useful details or patterns.
- If the data can't answer the question, say what the file does contain (its columns) and suggest a better question.
- Keep it short and clear.
