import ollama
import json
import os
import datetime
from rank_bm25 import BM25Okapi

# ==========================================
# 1. CONFIGURATION & WORKSPACE SETUP
# ==========================================
MODEL_NAME = 'llama3.2'
MAX_WINDOW = 10  # Sliding window size (last 10 messages)
MEMORY_FILE = "memory.json"

# Create the agent's workspace folders if they don't exist
for folder in ['drafts', 'approved', 'failed']:
    if not os.path.exists(folder):
        os.makedirs(folder)

# ==========================================
# 2. THE DOCKER BRIDGE (The Testing Lab)
# ==========================================
try:
    import docker
    # Connect to the local Docker daemon
    docker_client = docker.from_env()
    print("[HARNESS] Docker connected successfully.")
except Exception:
    print("[WARNING] Docker is not running or not installed. Code testing will be skipped.")
    docker_client = None

def test_script_in_docker(script_path, script_name):
    """
    Runs a python script inside an isolated, lightweight container.
    Returns (success_boolean, output_string).
    """
    if not docker_client:
        return False, "Docker client is not available."

    try:
        # We mount the 'drafts' folder into the container at /app
        # We use absolute paths to prevent Docker binding errors
        abs_drafts_path = os.path.abspath('drafts')
        
        container = docker_client.containers.run(
            "python:3.10-slim", # Lightweight official Python image
            f"python /app/{script_name}", # Command to run inside container
            volumes={abs_drafts_path: {'bind': '/app', 'mode': 'rw'}},
            remove=True, # Auto-delete container when done to save space
            stdout=True,
            stderr=True
        )
        # Docker returns bytes, we decode to string
        return True, container.decode('utf-8')
    except Exception as e:
        # If the script crashes, Docker returns the error in the exception
        return False, str(e)

# ==========================================
# 3. THE BRAIN CONNECTION (Ollama)
# ==========================================
def chat_with_model(messages):
    """Sends messages to the local Ollama model and returns the raw text."""
    try:
        response = ollama.chat(
            model=MODEL_NAME, 
            messages=messages 
        )
        return response['message']['content']
    except Exception as e:
        return f"Error connecting to Ollama: {e}"

# ==========================================
# 4. THE MEMORY STORAGE (The Librarian)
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
# 5. THE MEMORY SEARCH (The Retrieval Engine)
# ==========================================
def search_memory(user_prompt, top_n=2):
    """Searches memory.json using BM25 and returns formatted strings."""
    if not os.path.exists(MEMORY_FILE):
        return [] 
        
    with open(MEMORY_FILE, "r") as f:
        memories = json.load(f)
        
    if not memories:
        return []

    # Tokenize for BM25 (combining prompt, reply, and tags)
    tokenized_memories = []
    for mem in memories:
        text_to_search = f"{mem['user_prompt']} {mem['model_reply']} {' '.join(mem['tags'])}"
        tokenized_memories.append(text_to_search.lower().split(" "))
        
    tokenized_query = user_prompt.lower().split(" ")
    
    # Run BM25 algorithm
    bm25 = BM25Okapi(tokenized_memories)
    scores = bm25.get_scores(tokenized_query)
    
    # Sort by score (highest first)
    indexed_scores = list(enumerate(scores))
    indexed_scores.sort(key=lambda x: x[1], reverse=True)
    
    # Get top N indices
    top_indices = [idx for idx, score in indexed_scores[:top_n]]
    
    # Format the retrieved memories for the LLM
    retrieved_memories = []
    for idx in top_indices:
        mem = memories[idx]
        formatted_mem = (f"Time: {mem['timestamp']}\n"
                         f"User: {mem['user_prompt']}\n"
                         f"Assistant: {mem['model_reply']}")
        retrieved_memories.append(formatted_mem)
        
    return retrieved_memories

# ==========================================
# 6. THE CENTRAL LOOP (The Orchestrator)
# ==========================================
def run_harness():
    print("--- AUTOGENT BOOT SEQUENCE ---")
    
    # THE ARCHITECT SYSTEM PROMPT
    # Teaches the model to output JSON and use the "action" router
    system_prompt = """
    You are an AI agent. You must ALWAYS reply in valid JSON format.
    
    If you are just chatting, use this format:
    {
      "action": "reply",
      "reply": "Your text response here.",
      "tags": ["chat", "greeting"]
    }

    If the user asks you to write a Python script, use this format:
    {
      "action": "write_and_test",
      "reply": "I've written the script and sent it to the testing lab.",
      "script_name": "task_01.py",
      "script_content": "print('Hello Autogent')",
      "tags": ["python", "script", "test"]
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
        
        context_block = ""
        if relevant_memories:
            context_block = "Here are relevant past interactions to help you answer:\n\n" + "\n\n---\n\n".join(relevant_memories) + "\n\n"
            
        # --- PILLAR 1: SLIDING WINDOW ASSEMBLY ---
        messages_to_send = [
            {'role': 'system', 'content': system_prompt}
        ]
        
        if context_block:
            messages_to_send.append({'role': 'system', 'content': context_block})
            
        messages_to_send.extend(conversation_history[-MAX_WINDOW:])
        messages_to_send.append({'role': 'user', 'content': user_input})
        
        # --- SEND TO BRAIN ---
        print("[HARNESS] Thinking...")
        raw_reply = chat_with_model(messages_to_send)
        
        # --- PARSE JSON & ACTION ROUTER ---
        try:
            # Clean up markdown formatting if the model adds it
            clean_reply = raw_reply.replace("```json", "").replace("```", "").strip()
            data = json.loads(clean_reply)
            
            action = data.get('action', 'reply')
            actual_reply = data['reply']
            tags = data['tags']

            # --- THE DOCKER TESTING LAB ---
            if action == "write_and_test":
                script_name = data.get('script_name', 'script.py')
                script_content = data.get('script_content', '')
                
                # 1. Write to drafts
                draft_path = f"drafts/{script_name}"
                with open(draft_path, "w") as f:
                    f.write(script_content)
                print(f"[HARNESS] Script saved to {draft_path}. Sending to Docker...")
                
                # 2. Test in Docker
                success, output = test_script_in_docker(draft_path, script_name)
                
                # 3. Move based on result
                if success:
                    os.rename(draft_path, f"approved/{script_name}")
                    print(f"[HARNESS] ✅ SUCCESS! Script moved to approved/. Output: {output}")
                    actual_reply += f"\n\n[Test Result: SUCCESS]\n{output}"
                else:
                    os.rename(draft_path, f"failed/{script_name}")
                    print(f"[HARNESS] ❌ FAILED! Script moved to failed/. Error: {output}")
                    actual_reply += f"\n\n[Test Result: FAILED]\n{output}"

            # Save to long-term memory
            save_memory(user_input, actual_reply, tags)
            
            # Add to sliding window history
            conversation_history.append({'role': 'user', 'content': user_input})
            conversation_history.append({'role': 'assistant', 'content': clean_reply})
            
            print(f"[MODEL]: {actual_reply}")
            
        except json.JSONDecodeError:
            print(f"[HARNESS ERROR] Model didn't output valid JSON. Raw output: {raw_reply}")
            conversation_history.append({'role': 'user', 'content': user_input})
            conversation_history.append({'role': 'assistant', 'content': raw_reply})

if __name__ == "__main__":
    run_harness()
