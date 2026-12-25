# PageIndex Vectorless RAG CLI (Cloud + Gemini)

Minimal Python CLI implementing **vectorless, reasoning-based RAG** using the **PageIndex Cloud API** and **Google Gemini** (via LiteLLM).

Isme koi vector database, chunking ya embeddings nahi lagte — PageIndex PDF ko hierarchical tree (intelligent table of contents) mein convert karta hai, aur Gemini tool calls ke through us tree ko reason karke navigate karta hai.

## Setup

1. `.env.example` ko `.env` mein copy karein aur apni API keys daalein:
   ```powershell
   Copy-Item .env.example .env
   ```
   Required keys:
   - `PAGEINDEX_API_KEY` (https://dash.pageindex.ai se)
   - `GEMINI_API_KEY` (https://aistudio.google.com/apikey se)
   - `GEMINI_MODEL` (optional, default: `gemini/gemini-3.5-flash-lite`)

2. Virtual environment already bana hua hai aur packages installed hain. Agar kabhi reinstall karna ho:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

## Usage

```powershell
# 1. PDF upload & index karein (aur tree dekhein)
.\.venv\Scripts\python.exe rag_cli.py upload "path\to\document.pdf" --show-tree

# 2. Saare uploaded documents list karein
.\.venv\Scripts\python.exe rag_cli.py list

# 3. Document ka hierarchical tree index inspect karein
.\.venv\Scripts\python.exe rag_cli.py tree <doc_id> --summary

# 4. Single question poochhein (reasoning + tool calls + citations)
.\.venv\Scripts\python.exe rag_cli.py ask <doc_id> "What are the key takeaways?"

#    Gemini 2.5 Pro ya bina process trace ke:
.\.venv\Scripts\python.exe rag_cli.py ask <doc_id> "Summarize section 2" --model gemini/gemini-2.5-pro --no-process

# 5. Interactive multi-turn chat
.\.venv\Scripts\python.exe rag_cli.py chat <doc_id>

# 6. Document delete karein
.\.venv\Scripts\python.exe rag_cli.py delete <doc_id>
```

## Chat Commands
Inside `chat` mode:
- `/tree` — document outline dekhne ke liye
- `/clear` — conversation history reset karne ke liye
- `/exit` — quit karne ke liye
