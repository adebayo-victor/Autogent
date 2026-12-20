import ollama
import json
import os
import datetime
from rank_bm25 import BM25Okapi

# ==========================================
# 1. CONFIGURATION
# ==========================================
MODEL_NAME = 'llama3.2'
MAX_WINDOW = 10  # Sliding window size (last 10 messages)
MEMORY_FILE = "memory.json"

# ==========================================
# 2. THE BRAIN CONNECTION
# ==========================================
def chat_with_model(messages):
    """Sends messages to the local Ollama model."""
    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages
        )
        return response['message']['content']
    except Exception as e:
        return f"Error: {e}"

# ==========================================
# 3. THE MEMORY STORAGE (The Librarian)
# ==========================================
def save_memory(user_prompt, model_reply, tags):
    """Saves the interaction, tags, and timestamp to memory.json"""
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            memories = json.load(f)
    else:
        memories = []

    memories.append({
        "timestamp": datetime.datetime.now().isoformat(),
        "user_prompt": user_prompt,
        "model_reply": model_reply,
        "tags": tags
    })

    with open(MEMORY_FILE, "w") as f:
        json.dump(memories, f, indent=4)

    print(f"[HARNESS] Saved memory with tags: {tags}")

# ==========================================
# 4. THE MEMORY SEARCH (The Retrieval Engine)
# ==========================================
def search_memory(user_prompt, top_n=2):
    """Searches memory.json using BM25 and returns formatted strings."""
    if not os.path.exists(MEMORY_FILE):
        return []

    with open(MEMORY_FILE, "r") as f:
        memories = json.load(f)

    if not memories:
        return []

    # Tokenize for BM25
    tokenized_memories = []
    for mem in memories:
        # Combine prompt, reply, and tags for maximum searchability
        text_to_search = f"{mem['user_prompt']} {mem['model_reply']} {' '.join(mem['tags'])}"
        tokenized_memories.append(text_to_search.lower().split(" "))

    tokenized_query = user_prompt.lower().split(" ")

    # Run BM25
    bm25 = BM25Okapi(tokenized_memories)
    scores = bm25.get_scores(tokenized_query)

    # Sort by score (descending)
    indexed_scores = list(enumerate(scores))
    indexed_scores.sort(key=lambda x: x[1], reverse=True)

    # Get top N indices
    top_indices = [idx for idx, score in indexed_scores[:top_n]]

    # Format and return
    retrieved_memories = []
    for idx in top_indices:
        mem = memories[idx]
        formatted_mem = (
            f"Time: {mem['timestamp']}\n"
            f"User: {mem['user_prompt']}\n"
            f"Assistant: {mem['model_reply']}"
        )
        retrieved_memories.append(formatted_mem)

    return retrieved_memories

# ==========================================
# 5. THE CENTRAL LOOP (The Orchestrator)
# ==========================================
def run_harness():
    print("--- AUTOGENT BOOT SEQUENCE ---")

    # THE LIBRARIAN SYSTEM PROMPT
    system_prompt = """
    You are an AI assistant. You must ALWAYS reply in valid JSON format with exactly two keys:
    1. "reply": Your actual text response to the user.
    2. "tags": A list of 3-5 short, lowercase keywords that summarize the core concepts of this interaction for memory retrieval.

    Example:
    {
      "reply": "The capital of France is Paris.",
      "tags": ["france", "paris", "capital", "geography"]
    }
    """

    # This holds the sliding window (short-term memory)
    conversation_history = []

    while True:
        user_input = input("\n[YOU]: ")

        if user_input.lower() == 'exit':
            break

        # --- PILLAR 3 & 4: RETRIEVE LONG-TERM MEMORY ---
        relevant_memories = search_memory(user_input, top_n=2)

        # Build the context block to inject
        context_block = ""
        if relevant_memories:
            context_block = (
                "Here are relevant past interactions to help you answer:\n\n"
                + "\n\n---\n\n".join(relevant_memories)
                + "\n\n"
            )

        # --- PILLAR 1: SLIDING WINDOW ASSEMBLY ---
        # We build the final message list dynamically
        messages_to_send = [
            {'role': 'system', 'content': system_prompt}
        ]

        # Add context if we found memories
        if context_block:
            messages_to_send.append({
                'role': 'system',
                'content': context_block
            })

        # Add the sliding window (last N messages)
        messages_to_send.extend(conversation_history[-MAX_WINDOW:])

        # Add the current user prompt
        messages_to_send.append({
            'role': 'user',
            'content': user_input
        })

        # --- SEND TO BRAIN ---
        print("[HARNESS] Thinking...")
        raw_reply = chat_with_model(messages_to_send)

        # --- PARSE JSON & SAVE ---
        try:
            # Clean up markdown formatting if the model adds it
            clean_reply = raw_reply.replace("```json", "").replace("```", "").strip()
            data = json.loads(clean_reply)

            actual_reply = data['reply']
            tags = data['tags']

            # Save to long-term memory
            save_memory(user_input, actual_reply, tags)

            # Add to sliding window history
            conversation_history.append({
                'role': 'user',
                'content': user_input
            })
            conversation_history.append({
                'role': 'assistant',
                'content': clean_reply
            })

            print(f"[MODEL]: {actual_reply}")

        except json.JSONDecodeError:
            print(
                f"[HARNESS ERROR] Model didn't output valid JSON. "
                f"Raw output: {raw_reply}"
            )

            # Still add to history so the window doesn't break
            conversation_history.append({
                'role': 'user',
                'content': user_input
            })
            conversation_history.append({
                'role': 'assistant',
                'content': raw_reply
            })


if __name__ == "__main__":
    run_harness()