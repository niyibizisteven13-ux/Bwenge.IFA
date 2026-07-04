# IFA Business Development System Plan

## Purpose

IFA should support entrepreneurs and business operators with local market research, business planning, cashflow thinking, accounting discipline, and training-data capture.

## Local Modules

- Market research
- Business idea validation
- Entrepreneurship coaching
- Cashflow planning
- Accounting and ledger support
- Compliance and risk checks
- Report generation
- Training example capture
- Weakness Finder scoring and correction capture

## Local Database

The app stores local data in `ifa_data.json`.

The schema reference lives in `database/schema.json`.

Core collections:

- `businessProfiles`
- `businessIdeas`
- `marketResearch`
- `reports`
- `trainingExamples`
- `evaluations`
- `ledger`
- `trades`

## Business Development Workflow

1. Add a business idea.
2. Add market research.
3. Generate a business development report.
4. Add training examples from the workflow.
5. Score weak answers and promote corrections into `training_data/ifa_business_vault.jsonl`.
6. Train the tiny local model.
7. Improve `ifa_brain/` with better local knowledge.

## How It Helps

- Turns raw ideas into structured business plans.
- Helps entrepreneurs validate demand before spending heavily.
- Keeps market notes and reports in one local database.
- Builds a growing training dataset from real business support work.
- Keeps financial and compliance reasoning self-contained.
