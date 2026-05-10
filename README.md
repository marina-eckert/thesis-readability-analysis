# Readability Analysis of AI-Generated Educational Texts

Bachelor thesis pipeline — Constructor University Bremen, 2026.

## Requirements

pip install -r requirements.txt  
python -m spacy download en_core_web_sm

## Setup

1. Download SUBTLEX-US from ugent.be → save as data/subtlex_us.xlsx
2. Run: python scripts/prepare_subtlex.py
3. Add textbook excerpts manually
4. Set API keys: OPENAI_API_KEY and OPENROUTER_API_KEY

## Usage

python scripts/collect_llm.py  
python scripts/analyze.py  
python scripts/statistics.py  
python scripts/plot.py  
