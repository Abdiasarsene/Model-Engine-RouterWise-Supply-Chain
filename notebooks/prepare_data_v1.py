# Import
import pandas as pd
from scripts.utils.config import settings

# Load data
data_one=pd.read_excel(settings.dataset_one)
data_two=pd.read_csv(settings.dataset_two)

# Concatenate + Truncate
data_all = pd.concat([data_one, data_two], axis=1)
data_truncated = data_all.head(7895)

# Remove ID column
data_truncated=data_truncated.drop(columns=["ID"])
print(data_truncated.info())
# Export
# data_truncated.to_csv("./dataset/supply-chain-full-data.csv", index=False)
print("Done")