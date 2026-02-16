import pandas as pd

# Load dataset
df = pd.read_csv("data/dataset.csv", low_memory=False)

# Keep only required columns
df = df[["text", "label"]]

# Keep only valid labels
valid_labels = ["depressed", "neutral", "positive"]
df = df[df["label"].isin(valid_labels)]

# Remove empty rows
df.dropna(inplace=True)

# Save cleaned dataset
df.to_csv("data/dataset.csv", index=False)

print("✅ Dataset cleaned successfully")
print(df["label"].value_counts())
