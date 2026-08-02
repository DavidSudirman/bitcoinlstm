from datasets import load_dataset
import pandas as pd

# Load the dataset
dataset = load_dataset("imdb")

# Convert the 'train' split directly into a Pandas DataFrame
df = pd.DataFrame(dataset["train"])

# Save the DataFrame as a CSV file
df.to_csv("pandas_output.csv", index=False)
