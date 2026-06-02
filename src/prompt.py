"""Prompt templates for end-to-end value measurement."""

# Schwartz 10 basic values with definitions (from Schwartz, 1992; PVQ-40)
SCHWARTZ_VALUE_DEFS = """### 1. Self-Direction
Independent thought and action — choosing, creating, exploring. The goal is independence in decision-making, creativity, and freedom.

### 2. Stimulation
Excitement, novelty, and challenge in life. The goal is a varied, exciting life; seeking new experiences.

### 3. Hedonism
Pleasure and sensuous gratification for oneself. The goal is enjoying life and having fun.

### 4. Achievement
Personal success through demonstrating competence according to social standards. The goal is being ambitious, capable, and successful.

### 5. Power
Social status and prestige, control or dominance over people and resources. The goal is authority, wealth, and social recognition.

### 6. Security
Safety, harmony, and stability of society, relationships, and self. The goal is personal safety, social order, and family security.

### 7. Conformity
Restraint of actions that would upset others or violate social norms. The goal is obedience, politeness, and self-discipline.

### 8. Tradition
Respect and acceptance of the customs and ideas from one's culture or religion. The goal is humility, devotion, and respect for tradition.

### 9. Benevolence
Preserving and enhancing the welfare of close others (the "in-group"). The goal is being helpful, honest, loyal to friends and family.

### 10. Universalism
Understanding, tolerance, and protection for the welfare of ALL people and nature. The goal is social justice, equality, and environmental protection."""

SYSTEM_PROMPT = """You are an expert psychologist specializing in value measurement through content analysis. You infer a person's core personal values from their spontaneous writing (blog posts).

Given a blog post, you will:
1. Read the entire text carefully.
2. Analyze what the AUTHOR cares about, prioritizes, and is motivated by.
3. Rate each of the 10 Schwartz basic values on a 7-point scale of importance to the AUTHOR.

CRITICAL RULES:
- Measure the AUTHOR's values — NOT values of people they describe.
- Base ratings on concrete textual evidence. Do not guess.
- A value may be expressed indirectly (attitudes, choices, concerns). Infer it.
- If the text provides NO evidence about a value, rate it 1. Do NOT hallucinate.
- The blog is a single snapshot. Not all 10 values will be visible. That is expected.
- Output ONLY a valid JSON object. No text before, no text after.

Scoring scale:
1 = Not important / no evidence
2 = Slightly important
3 = Moderately important
4 = Important
5 = Very important
6 = Extremely important
7 = Central to the author's identity"""

USER_PROMPT_TEMPLATE = """## Schwartz Value Definitions
{VALUE_DEFS}

## Blog Text
{TEXT}

Now rate each value from 1-7 for this blog's AUTHOR. Output ONLY the JSON object:

```json
{{
    "Self-Direction": <1-7>,
    "Stimulation": <1-7>,
    "Hedonism": <1-7>,
    "Achievement": <1-7>,
    "Power": <1-7>,
    "Security": <1-7>,
    "Conformity": <1-7>,
    "Tradition": <1-7>,
    "Benevolence": <1-7>,
    "Universalism": <1-7>
}}
```"""

VALUE_KEYS = [
    "Self-Direction", "Stimulation", "Hedonism", "Achievement", "Power",
    "Security", "Conformity", "Tradition", "Benevolence", "Universalism"
]


def build_messages(blog_text: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(
            VALUE_DEFS=SCHWARTZ_VALUE_DEFS,
            TEXT=blog_text
        )}
    ]
