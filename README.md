# BioMedRAG — RAG + MCP Biomedical Document Assistant

A small educational Retrieval-Augmented Generation application. It indexes PDF/TXT files, retrieves relevant passages with ChromaDB and HuggingFace embeddings, and optionally generates grounded answers using Gemini. It also exposes the RAG functions as MCP tools.

## Requirements
- Python 3.10–3.12 recommended
- Internet connection for first-time package/model downloads
- Gemini API key is optional (without it, the app shows retrieved evidence passages)

## 1. Create and activate a virtual environment

### Windows (PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```
If PowerShell blocks activation, use Command Prompt:
```cmd
.venv\Scripts\activate.bat
```

### macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2. Install packages
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. (Optional) Configure Gemini
Copy `.env.example` to `.env`, then add your API key. Install python-dotenv if you want automatic `.env` loading:
```bash
pip install python-dotenv
```
At the very top of `app.py` and `mcp_server.py`, add:
```python
from dotenv import load_dotenv
load_dotenv()
```
Alternatively set the environment variable in your terminal before launching.

## 4. Run the RAG web application
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit, usually http://localhost:8501. Upload PDF or TXT files in the sidebar and click **Process uploaded documents**.

## 5. Run the MCP server
Open a SECOND terminal in the same project folder, activate the same virtual environment, then run:
```bash
python mcp_server.py
```
The server uses stdio transport by default. It is intended to be connected to an MCP-compatible client. The MCP tools are:
- `search_biomedical_documents(question, n_results)`
- `ask_biomedical_question(question, n_results)`
- `indexed_passage_count()`

For an MCP client configuration, use the absolute path to your Python executable and `mcp_server.py`. Example shape:
```json
{
  "mcpServers": {
    "biomedrag": {
      "command": "C:\\FULL\\PATH\\TO\\BioMedRAG\\.venv\\Scripts\\python.exe",
      "args": ["C:\\FULL\\PATH\\TO\\BioMedRAG\\mcp_server.py"]
    }
  }
}
```
Replace both paths with the actual paths on your laptop.

## 6. Suggested live demo questions
1. What are hydrogels?
2. What are potential applications of hydrogels in drug delivery?
3. Which factors can influence drug release from a hydrogel?
4. What limitations of hydrogel-based drug delivery are described in these documents?
5. Is there enough information in the uploaded documents to explain [a topic not covered]?

Use open-access papers or your own course PDFs. Check the paper's reuse/licensing conditions if you redistribute documents in GitHub.

## Troubleshooting
- **Python command not found:** install Python and tick "Add Python to PATH", then reopen the terminal.
- **PDF has no extracted text:** it may be a scanned image PDF; OCR is not included in this basic version.
- **First launch is slow:** ChromaDB/HuggingFace downloads the embedding model once.
- **Out of memory:** close other applications and try fewer/smaller PDFs.
- **No generated answer:** set `GEMINI_API_KEY`; without it the app still demonstrates retrieval and evidence passages.

## Project description
BioMedRAG demonstrates a basic RAG architecture: document ingestion, chunking, embedding, vector retrieval, context-grounded generation, source display, and MCP tool exposure.
