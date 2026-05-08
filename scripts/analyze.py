import textstat
import spacy
import pandas as pd
import os

nlp = spacy.load("en_core_web_sm")

# Load SUBTLEX-US frequency list (top 10k words)
with open("data/subtlex_top10k.txt", encoding="utf-8") as f:
    FREQ_LIST = set(line.strip().lower() for line in f)

# All corpus sources with metadata
# Format: (folder_name, source_type, model_label, prompt_verb, audience_level)
SOURCES = [
    ("yule",                          "Textbook",  "yule",    None,       None),
    ("anderson",                      "Textbook",  "anderson",None,       None),
    ("kracht",                        "Textbook",  "kracht",  None,       None),
    ("wikipedia",                     "Wikipedia", "—",       None,       None),
    ("gpt54_define_beginner",         "LLM",       "gpt54",   "define",   "beginner"),
    ("gpt54_define_undergraduate",    "LLM",       "gpt54",   "define",   "undergraduate"),
    ("gpt54_explain_beginner",        "LLM",       "gpt54",   "explain",  "beginner"),
    ("gpt54_explain_undergraduate",   "LLM",       "gpt54",   "explain",  "undergraduate"),
    ("gpt54_describe_beginner",       "LLM",       "gpt54",   "describe", "beginner"),
    ("gpt54_describe_undergraduate",  "LLM",       "gpt54",   "describe", "undergraduate"),
    ("claude_define_beginner",        "LLM",       "claude",  "define",   "beginner"),
    ("claude_define_undergraduate",   "LLM",       "claude",  "define",   "undergraduate"),
    ("claude_explain_beginner",       "LLM",       "claude",  "explain",  "beginner"),
    ("claude_explain_undergraduate",  "LLM",       "claude",  "explain",  "undergraduate"),
    ("claude_describe_beginner",      "LLM",       "claude",  "describe", "beginner"),
    ("claude_describe_undergraduate", "LLM",       "claude",  "describe", "undergraduate"),
    ("gemini_define_beginner",        "LLM",       "gemini",  "define",   "beginner"),
    ("gemini_define_undergraduate",   "LLM",       "gemini",  "define",   "undergraduate"),
    ("gemini_explain_beginner",       "LLM",       "gemini",  "explain",  "beginner"),
    ("gemini_explain_undergraduate",  "LLM",       "gemini",  "explain",  "undergraduate"),
    ("gemini_describe_beginner",      "LLM",       "gemini",  "describe", "beginner"),
    ("gemini_describe_undergraduate", "LLM",       "gemini",  "describe", "undergraduate"),
]

# All 11 topic IDs
TOPICS = [f"T{str(i).zfill(2)}" for i in range(1, 12)]

def compute_metrics(text, source, source_type, model, verb, level, tid):
    """Compute all readability and linguistic metrics for a single text excerpt."""
    doc = nlp(text)

    # Mean sentence length (alpha tokens only, excluding punctuation)
    sents = list(doc.sents)
    sent_lens = [len([t for t in s if t.is_alpha]) for s in sents]
    msl = sum(sent_lens) / len(sent_lens) if sent_lens else 0

    # Standardised type-token ratio on first 200 content words
    content_words = [t.lower_ for t in doc if t.is_alpha and not t.is_stop][:200]
    ttr = len(set(content_words)) / len(content_words) if content_words else 0

    # Low-frequency vocabulary: proportion of content words not in SUBTLEX top 10k
    content_pos = {"NOUN", "VERB", "ADJ", "ADV"}
    content_lemmas = [t.lemma_.lower() for t in doc if t.pos_ in content_pos and t.is_alpha]
    lfv = (
        len([w for w in content_lemmas if w not in FREQ_LIST]) / len(content_lemmas)
        if content_lemmas else 0
    )

    # Mean word length in characters
    alpha_tokens = [t.text for t in doc if t.is_alpha]
    mwl = sum(len(w) for w in alpha_tokens) / len(alpha_tokens) if alpha_tokens else 0

    return {
        "source":       source,
        "source_type":  source_type,
        "model":        model,
        "verb":         verb,
        "level":        level,
        "topic":        tid,
        "word_count":   len(text.split()),
        "fre":          round(textstat.flesch_reading_ease(text), 2),
        "fkgl":         round(textstat.flesch_kincaid_grade(text), 2),
        "gfi":          round(textstat.gunning_fog(text), 2),
        "smog":         round(textstat.smog_index(text), 2),
        "cli":          round(textstat.coleman_liau_index(text), 2),
        "ari":          round(textstat.automated_readability_index(text), 2),
        "msl":          round(msl, 2),
        "ttr":          round(ttr, 3),
        "lfv":          round(lfv, 3),
        "mwl":          round(mwl, 2),
    }

rows = []
missing = []

for (source, source_type, model, verb, level) in SOURCES:
    for tid in TOPICS:
        path = f"corpus/{source}/{tid}.txt"

        if not os.path.exists(path):
            missing.append(path)
            continue

        with open(path, encoding="utf-8") as f:
            text = f.read().strip()

        if len(text.split()) < 100:
            print(f"WARNING: too short ({len(text.split())} words) — {path}")
            continue

        row = compute_metrics(text, source, source_type, model, verb, level, tid)
        rows.append(row)

df = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
df.to_csv("results/all_metrics.csv", index=False)

print(f"\nTotal rows collected: {len(df)}")
print(f"Missing files skipped: {len(missing)}")
if missing:
    for m in missing[:10]:
        print(f"  {m}")
    if len(missing) > 10:
        print(f"  ... and {len(missing) - 10} more")

print("\n--- Mean FRE by source (sorted) ---")
print(df.groupby("source")["fre"].mean().round(2).sort_values(ascending=False))