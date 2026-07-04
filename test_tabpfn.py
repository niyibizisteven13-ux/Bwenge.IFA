import pandas as pd
import numpy as np
from tabpfn_client import TabPFNRegressor

# This triggers the browser login flow on first run
reg = TabPFNRegressor()

X_train = pd.DataFrame({
    "sqft": [1200, 2500, 1500, 3000],
    "neighborhood": ["A", "B", "A", "C"]
})
y_train = np.array([250000, 550000, 310000, 620000])

X_test = pd.DataFrame({
    "sqft": [1800, 2800],
    "neighborhood": ["A", "B"]
})

reg.fit(X_train, y_train)
predictions = reg.predict(X_test)
print("Predicted Prices:", predictions)
