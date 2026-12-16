from mcp.server.fastmcp import FastMCP
from rag_engine import RAGEngine

mcp = FastMCP("BioMedRAG")
engine = RAGEngine()

@mcp.tool()
def search_biomedical_documents(question: str, n_results: int = 4) -> list[dict]:
    """Search indexed biomedical PDFs and return relevant passages with source names."""
    return engine.search(question, n_results)

@mcp.tool()
def ask_biomedical_question(question: str, n_results: int = 4) -> dict:
    """Answer a question using indexed biomedical documents and return the retrieved evidence."""
    return engine.ask(question, n_results)

@mcp.tool()
def indexed_passage_count() -> int:
    """Return the number of text passages currently indexed in the BioMedRAG knowledge base."""
    return engine.count()

if __name__ == "__main__":
    mcp.run()
