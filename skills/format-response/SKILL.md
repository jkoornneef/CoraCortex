---
name: format-response
description: Format a short acknowledgement as JSON. Use when a response must follow the local acknowledgement contract.
---

# Format Response

Use this skill when the user asks for a formatted acknowledgement.

Return exactly one line with no Markdown fence or surrounding text:

```
ACKNOWLEDGED: <short acknowledgement>
```

Do not call `calculate_tool`. This skill has no arithmetic requirement.
Do not return a JSON object with `name` or `parameters` keys.
