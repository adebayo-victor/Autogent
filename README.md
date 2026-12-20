# Autogent
# Autogent  A self-modifying AI agent harness.   ## Architecture Autogent is designed as a central kernel where the LLM only expresses intent, and the harness handles all execution, file I/O, and security.  

![Autogent Architecture Sketch](/IMG_20261219_105932640.jpg)



# Autogent: A Lightweight, Self-Modifying AI Agent Harness

Autogent is a local-first, lightweight AI agent harness built from scratch. It is designed to be the foundational engine for autonomous systems—capable of writing, testing, and executing its own code without relying on heavy cloud APIs or bloated RAG stacks.

## Development Timeline
- **December 19, 2026:** Built the Brain (Ollama integration), Sliding Window, JSON-tagged Long-Term Memory, BM25 Retrieval, and the `MIN_RELEVANCE_SCORE` hallucination guardrail.
- **December 20, 2026:** Built the Docker Sandbox, Reflection Loop (self-correction via tracebacks), Dependency Management, and the Tool Registry (Manager Pattern).

## The Philosophy
Most AI agents today rely on massive vector databases, embedding models, and cloud APIs ("RAG wildlife"). Autogent takes the opposite approach:
- **Local-First:** Runs entirely on local hardware using Ollama.
- **Zero Vector DBs:** Uses BM25 and JSON tagging for fast, lightweight memory retrieval.
- **Sandboxed Execution:** Code is never run on the host machine. It is tested in isolated Docker containers.

## Architecture

### 1. The Brain (Ollama)
The LLM (e.g., `llama3.2`) acts as a stateless function. It does not hold the context; the Python harness does.

### 2. The Memory System
- **Short-Term:** A sliding window of the last N messages.
- **Long-Term:** The model is forced to output JSON with a `tags` array for every interaction. The harness saves this to `memory.json`.
- **Retrieval:** BM25 searches the tags and text. A `MIN_RELEVANCE_SCORE` guardrail prevents the model from hallucinating when no relevant memory is found.

### 3. The Sandbox & Reflection Loop
When asked to write code, Autogent enters a Builder loop:
1. Writes the script to a `drafts/` folder.
2. Spins up an isolated Docker container (`python:3.10-slim`).
3. Installs declared dependencies (`pip install ...`) and runs the script.
4. **If it fails:** The harness catches the traceback, feeds it back to the model, and the model fixes the code (up to 3 retries).
5. **If it succeeds:** The script is moved to `approved/`.

### 4. The Tool Registry (Manager Pattern)
Approved scripts are registered in `tools.json` with their descriptions and dependencies. 
Instead of rewriting code, Autogent can now look at its registry and *delegate* tasks to its previously approved tools. 
*Note: Currently, the entire tool registry is injected into the System Prompt for the LLM to match via attention. As the registry scales, this will be upgraded to a BM25 search to save context tokens.*

## Next Steps
- **Secrets Vault (Blind Injection):** Building a system where the agent can request API keys, the user injects them into the Docker environment variables, and the model receives only the output—never the secret itself.
- **File System Integration:** Teaching the agent to read and parse external files (READMEs, CSVs) to expand its context window.

## Tech Stack
- Python 3.10+
- Ollama (Local LLM)
- Docker (Sandboxing)
- Rank-BM25 (Memory Retrieval)

---
*Built by an Optometry Student who prefers building engines over using them.*
