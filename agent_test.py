import numpy as np
import pandas as pd
from tabfm import TabFMClassifier
from tabfm import tabfm_v1_0_0_jax as tabfm_v1_0_0

print("1. Loading TabFM Pre-trained Brain (This might take a moment to download weights)...")
model = tabfm_v1_0_0.load()
agent_brain = TabFMClassifier(model=model)

print("2. Providing Financial Context Examples...")
# Historical context for the agent (e.g., Investment Risk Profiles)
financial_context_df = pd.DataFrame({
    "age": [25, 60, 18, 45],
    "income": [85000, 120000, 20000, 65000],
    "employment": ["Employed", "Retired", "Student", "Self-Employed"]
})
decisions = np.array(["Aggressive", "Conservative", "Conservative", "Moderate"])

# Anchor the model to your data
agent_brain.fit(financial_context_df, decisions)

print("3. Querying Agent with a new client...")
new_client = pd.DataFrame({
    "age": [28],
    "income": [90000],
    "employment": ["Employed"]
})

prediction = agent_brain.predict(new_client)
print(f"\n[AGENT DECISION]: Recommend {prediction[0]} Portfolio")
