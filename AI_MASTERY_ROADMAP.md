# IFA AI Mastery Roadmap

Goal: build a local assistant that handles mathematics, physics, economics, science, English, and Kinyarwanda with stable routing, visible reasoning, and verifiable answers.

## Core Principle

Do not ask one small language model to do everything alone.

Use this routing order:

1. Deterministic tools for exact work.
2. Retrieval/memory for known project knowledge.
3. Neural model for explanation, language, tutoring, and conversation.
4. Rule fallback only when the neural path fails.

## Phase 7A: Stable School Math

Target skills:

- Arithmetic
- Linear equations
- Quadratics
- Geometry
- Trigonometry
- Statistics
- Number theory
- Word problems

Training format:

```text
Problem:
Step 1:
Step 2:
Answer:
Check:
```

Tooling:

- Keep `mathParser.ts` as the deterministic first path.
- Add new solver branches for common patterns.
- Train GPT-2 only to explain, not to compute exact arithmetic.

## Phase 7B: Physics

Target skills:

- Motion: speed, velocity, acceleration
- Forces: F = ma
- Energy: kinetic, potential, conservation
- Waves: frequency, wavelength, speed
- Electricity: Ohm's law, power

Training format:

```text
Problem:
Known values:
Formula:
Substitution:
Answer:
Units check:
```

## Phase 7C: Economics

Target skills:

- Supply and demand
- Elasticity
- Inflation
- Interest rates
- Opportunity cost
- Profit, revenue, cost
- GDP, unemployment, exchange rates

Training format:

```text
Direct answer:
Reason:
Example:
Risk or limitation:
```

## Phase 7D: General Science

Target skills:

- Biology basics
- Chemistry basics
- Earth science
- Scientific method
- Cause and effect explanations

Training format:

```text
Direct answer:
How it works:
Why it matters:
Common misconception:
```

## Phase 7E: English

Target skills:

- Grammar correction
- Simple explanations
- Essay outlines
- Summaries
- Tone rewriting
- Reading comprehension

Training format:

```text
Correction:
Why:
Better version:
```

## Phase 7F: Kinyarwanda

Target skills:

- Everyday translation
- Kinyarwanda-English explanations
- Polite greetings
- Simple grammar
- Local business vocabulary
- Bilingual tutoring

Important rule:

If uncertain in Kinyarwanda, say so and offer a careful approximation.

Training format:

```text
English:
Kinyarwanda:
Meaning:
Usage note:
```

## Evaluation Gates

Before a checkpoint becomes production:

- Math: 90% deterministic route pass
- Physics: 80% formula/units correctness
- Economics: 80% causal explanation correctness
- Science: 80% misconception handling
- English: 85% clarity and grammar
- Kinyarwanda: 75% useful bilingual response with uncertainty when needed

## Immediate Next Work

1. Add 50-100 examples per domain.
2. Keep deterministic solvers for exact math and formulas.
3. Fine-tune in small checkpoints.
4. Validate with unseen questions.
5. Promote only after route and answer quality pass.
