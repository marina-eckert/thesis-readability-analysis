# Get the most frequesntly used 10000 words from subtlex
import pandas as pd

df = pd.read_excel("data/subtlex_us.xlsx")
df["Word"].str.lower().head(10000).to_csv(
    "data/subtlex_top10k.txt", index=False, header=False
)
print("Done — saved data/subtlex_top10k.txt")
print(f"Total words: {len(df)}")