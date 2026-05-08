import os
import time
from openai import OpenAI

# OpenAI client for GPT-5.4
openai_client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"]
)

# OpenRouter client for Claude and Gemini (uses Openrouter)
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"]
)

# 11 topics with descriptive names for prompts
TOPIC_NAMES = {
    "T01": "the International Phonetic Alphabet and problems with English orthography",
    "T02": "consonant articulation and place of articulation",
    "T03": "phonemes and allophones",
    "T04": "minimal pairs in phonology",
    "T05": "assimilation as a phonological process",
    "T06": "the definition of a morpheme",
    "T07": "free and bound morphemes",
    "T08": "inflectional and derivational morphology",
    "T09": "phrase structure rules and syntactic tree diagrams",
    "T10": "recursion in syntax",
    "T11": "lexical and functional categories (parts of speech)",
}

# 6 prompt conditions: verb x audience level
PROMPT_TEMPLATES = {
    "define_beginner": (
        "Define {topic} in linguistics for someone with no prior linguistics background. "
        "Use simple language and everyday examples. Aim for about 550 words. "
        "Write in continuous prose without bullet points or headers."
    ),
    "define_undergraduate": (
        "Define {topic} in linguistics for a first-year undergraduate linguistics student. "
        "Use appropriate technical terminology and include relevant examples. "
        "Aim for about 550 words. Write in continuous prose without bullet points or headers."
    ),
    "explain_beginner": (
        "Explain {topic} in linguistics for someone with no prior linguistics background. "
        "Use simple language and everyday examples. Aim for about 550 words. "
        "Write in continuous prose without bullet points or headers."
    ),
    "explain_undergraduate": (
        "Explain {topic} in linguistics for a first-year undergraduate linguistics student. "
        "Use appropriate technical terminology and include relevant examples. "
        "Aim for about 550 words. Write in continuous prose without bullet points or headers."
    ),
    "describe_beginner": (
        "Describe {topic} in linguistics for someone with no prior linguistics background. "
        "Use simple language and everyday examples. Aim for about 550 words. "
        "Write in continuous prose without bullet points or headers."
    ),
    "describe_undergraduate": (
        "Describe {topic} in linguistics for a first-year undergraduate linguistics student. "
        "Use appropriate technical terminology and include relevant examples. "
        "Aim for about 550 words. Write in continuous prose without bullet points or headers."
    ),
}

# Model configurations
MODELS = {
    "gpt54": {
        "client": "openai",
        "model_id": "gpt-5.4-2026-03-05",
        "folder": "gpt54",
    },
    "claude": {
        "client": "openrouter",
        "model_id": "anthropic/claude-sonnet-4-6",
        "folder": "claude",
    },
    "gemini": {
        "client": "openrouter",
        "model_id": "google/gemini-2.5-flash",
        "folder": "gemini",
    },
}

def query_model(prompt, model_key, retries=3):
    """Query a model with retry logic. Returns response text or None."""
    config = MODELS[model_key]
    client = openai_client if config["client"] == "openai" else openrouter_client

    for attempt in range(retries):
        try:
            if model_key == "gpt54":
                response = client.chat.completions.create(
                    model=config["model_id"],
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    max_completion_tokens=900,
                )
            else:
                response = client.chat.completions.create(
                    model=config["model_id"],
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    max_tokens=900,
                )
            return response.choices[0].message.content

        except Exception as e:
            print(f"  [{model_key}] Error on attempt {attempt + 1}: {e}")
            if "429" in str(e):
                wait = 30 * (attempt + 1)
                print(f"  Rate limited — waiting {wait}s before retry...")
                time.sleep(wait)
            else:
                time.sleep(3)
    return None

def create_output_dirs():
    """Create all output directories for corpus."""
    for model_key, config in MODELS.items():
        for condition in PROMPT_TEMPLATES:
            path = f"corpus/{config['folder']}_{condition}"
            os.makedirs(path, exist_ok=True)

def already_collected(model_key, condition, tid):
    """Check if a file has already been collected (allows resuming)."""
    config = MODELS[model_key]
    path = f"corpus/{config['folder']}_{condition}/{tid}.txt"
    return os.path.exists(path)

def save_response(model_key, condition, tid, text):
    """Save a model response to the appropriate corpus file."""
    config = MODELS[model_key]
    path = f"corpus/{config['folder']}_{condition}/{tid}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

# Main collection loop
create_output_dirs()

total = len(TOPIC_NAMES) * len(PROMPT_TEMPLATES) * len(MODELS)
done = 0

for tid, topic_name in TOPIC_NAMES.items():
    for condition, template in PROMPT_TEMPLATES.items():
        prompt = template.format(topic=topic_name)

        for model_key in MODELS:
            done += 1
            label = f"[{done}/{total}] {tid} / {condition} / {model_key}"

            # Skip if already collected
            if already_collected(model_key, condition, tid):
                print(f"  SKIP {label}")
                continue

            print(f"  Querying {label} ...")
            text = query_model(prompt, model_key)

            if text:
                save_response(model_key, condition, tid, text)
                word_count = len(text.split())
                print(f"  OK — {word_count} words")
            else:
                print(f"  FAILED — no response saved")

            # Rate limiting between requests
            time.sleep(1.5)

print("\nCollection complete.")
print("Check corpus/ folders for output files.")