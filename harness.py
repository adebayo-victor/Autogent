import ollama
import json
import os
import datetime
from rank_bm25 import BM25Okapi

# ==========================================
# 1. CONFIGURATION & WORKSPACE SETUP
# ==========================================
MODEL_NAME = 'llama3.2'
MAX_WINDOW = 10
MEMORY_FILE = "memory.json"
TOOLS_FILE = "tools.json"
MAX_RETRIES = 3
MIN_RELEVANCE_SCORE = 2.0  # Guard rail: If the best memory match is below this, ignore it.

for folder in ['drafts', 'approved', 'failed']:
    if not os.path.exists(folder):
        os.makedirs(folder)

# ==========================================
# 2. THE DOCKER SANDBOX (The Testing Lab)
# ==========================================
try:
    import docker
    docker_client = docker.from_env()
    print("[HARNESS] Docker connected successfully.")
except Exception:
    print("[WARNING] Docker is not running or not installed. Code testing will be skipped.")
    docker_client = None


class Sandbox:
    def __init__(self, image="python:3.10-slim", mount_host="drafts", mount_container="/app"):
        self.image = image
        self.mount_host = os.path.abspath(mount_host)
        self.mount_container = mount_container
        self.container = None

    def start(self):
        if not docker_client:
            return False

        self.container = docker_client.containers.run(
            self.image,
            "sleep infinity",
            detach=True,
            volumes={
                self.mount_host: {
                    'bind': self.mount_container,
                    'mode': 'rw'
                }
            }
        )
        return True

    def run_script(self, script_name, dependencies=None):
        if not self.container:
            return False, "Sandbox container is not running."

        deps = dependencies or []
        install = f"pip install --quiet {' '.join(deps)} && " if deps else ""
        cmd = f"sh -c '{install}python {self.mount_container}/{script_name}'"

        exit_code, output = self.container.exec_run(cmd)

        return exit_code == 0, output.decode('utf-8', errors='replace')

    def cleanup(self):
        if self.container:
            try:
                self.container.remove(force=True)
            except Exception:
                pass

            self.container = None


# ==========================================
# 3. THE TOOL REGISTRY (The Manager's Clipboard)
# ==========================================
def load_tools():
    if os.path.exists(TOOLS_FILE):
        with open(TOOLS_FILE, "r") as f:
            return json.load(f)

    return []


def save_tool(tool_name, description, dependencies):
    tools = load_tools()

    # Update if exists, else append
    tool_exists = False

    for t in tools:
        if t['name'] == tool_name:
            t['description'] = description
            t['dependencies'] = dependencies
            tool_exists = True
            break

    if not tool_exists:
        tools.append({
            "name": tool_name,
            "description": description,
            "dependencies": dependencies
        })

    with open(TOOLS_FILE, "w") as f:
        json.dump(tools, f, indent=4)

    print(f"[HARNESS] Tool registered/updated: {tool_name}")


# ==========================================
# 4. THE BRAIN CONNECTION (Ollama)
# ==========================================
def chat_with_model(messages):
    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages
        )

        return response['message']['content']

    except Exception as e:
        err = str(e)

        if "terminated" in err or "500" in err or "connection" in err.lower():
            print("[HARNESS] ⚠️ Brain (Ollama) is dead. Restart it: 'ollama serve &'")

            return json.dumps({
                "action": "reply",
                "reply": "My brain crashed. Tell me to restart Ollama.",
                "tags": ["error", "ollama_down"]
            })

        return f"Error connecting to Ollama: {e}"


# ==========================================
# 5. THE MEMORY STORAGE (The Librarian)
# ==========================================
def save_memory(user_prompt, model_reply, tags):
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


def search_memory(user_prompt, top_n=2):
    if not os.path.exists(MEMORY_FILE):
        return []

    with open(MEMORY_FILE, "r") as f:
        memories = json.load(f)

    if not memories:
        return []

    tokenized_memories = []

    for mem in memories:
        text_to_search = (
            f"{mem['user_prompt']} "
            f"{mem['model_reply']} "
            f"{' '.join(mem['tags'])}"
        )

        tokenized_memories.append(text_to_search.lower().split(" "))

    tokenized_query = user_prompt.lower().split(" ")

    bm25 = BM25Okapi(tokenized_memories)
    scores = bm25.get_scores(tokenized_query)

    # --- THE GUARD RAIL ---
    # If the best score is below our threshold, the memory is irrelevant.
    if max(scores) < MIN_RELEVANCE_SCORE:
        return []

    indexed_scores = list(enumerate(scores))
    indexed_scores.sort(key=lambda x: x[1], reverse=True)

    top_indices = [idx for idx, score in indexed_scores[:top_n]]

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
# 6. THE CENTRAL LOOP (The Orchestrator)
# ==========================================
def run_harness():
    print("--- AUTOGENT BOOT SEQUENCE ---")

    available_tools = load_tools()
    tools_context = ""

    if available_tools:
        tools_list = "\n".join([
            f"- {t['name']}: {t['description']} "
            f"(Requires: {', '.join(t.get('dependencies', []))})"
            for t in available_tools
        ])

        tools_context = (
            f"\nYou have access to the following approved tools:\n"
            f"{tools_list}\n"
        )

    system_prompt = f"""
    You are an AI agent. You must ALWAYS reply in valid JSON format.
    {tools_context}

    ACTIONS:
    1. "reply": Just chatting. If you do not know the answer and have no tools/memory to help, say "I don't know."
    2. "write_and_test": Writing a NEW python script. You MUST provide "dependencies" (list of pip packages) and "description".
    3. "run_tool": Use an EXISTING tool from the list above.

    FORMATS:
    Chat: {{"action": "reply", "reply": "...", "tags": ["chat"]}}

    New Script: {{"action": "write_and_test", "reply": "...", "script_name": "math.py", "script_content": "...", "dependencies": ["numpy"], "description": "Calculates square roots", "tags": ["math"]}}

    Use Tool: {{"action": "run_tool", "reply": "...", "tool_name": "math.py", "tags": ["math"]}}
    """

    conversation_history = []

    while True:
        user_input = input("\n[YOU]: ")

        if user_input.lower() == 'exit':
            break

        relevant_memories = search_memory(user_input, top_n=2)
        context_block = ""

        if relevant_memories:
            context_block = (
                "Here are relevant past interactions:\n\n"
                + "\n\n---\n\n".join(relevant_memories)
                + "\n\n"
            )
        else:
            context_block = (
                "No relevant past memories found. "
                "Do not hallucinate past events.\n\n"
            )

        messages_to_send = [
            {'role': 'system', 'content': system_prompt}
        ]

        if context_block:
            messages_to_send.append({
                'role': 'system',
                'content': context_block
            })

        messages_to_send.extend(conversation_history[-MAX_WINDOW:])
        messages_to_send.append({
            'role': 'user',
            'content': user_input
        })

        print("[HARNESS] Thinking...")
        raw_reply = chat_with_model(messages_to_send)

        try:
            clean_reply = (
                raw_reply
                .replace("```json", "")
                .replace("```", "")
                .strip()
            )

            data = json.loads(clean_reply)
            action = data.get('action', 'reply')
            actual_reply = data['reply']
            tags = data['tags']

            # --- ACTION 1: WRITE & TEST (The Builder) ---
            if action == "write_and_test":
                script_name = data.get('script_name', 'script.py')
                description = data.get('description', 'Unknown tool')
                dependencies = data.get('dependencies', [])

                current_data = data
                final_success = False
                last_output = ""

                sandbox = Sandbox(mount_host='drafts')

                if not sandbox.start():
                    actual_reply += "\n\n[Test Result: SKIPPED] Docker unavailable."

                else:
                    attempt = 0

                    while attempt < MAX_RETRIES:
                        attempt += 1

                        print(
                            f"[HARNESS] Attempt {attempt}/{MAX_RETRIES} "
                            f"for {script_name}..."
                        )

                        with open(f"drafts/{script_name}", "w") as f:
                            f.write(current_data.get('script_content', ''))

                        success, last_output = sandbox.run_script(
                            script_name,
                            current_data.get('dependencies', [])
                        )

                        if success:
                            final_success = True
                            break

                        error_feedback = (
                            f"Your script '{script_name}' FAILED with this error:\n"
                            f"{last_output}\n"
                            f"Fix it and return the corrected JSON. "
                            f"If you can't, return action: reply."
                        )

                        retry_messages = messages_to_send + [
                            {
                                'role': 'user',
                                'content': error_feedback
                            }
                        ]

                        raw2 = chat_with_model(retry_messages)

                        try:
                            cleaned2 = (
                                raw2
                                .replace("```json", "")
                                .replace("```", "")
                                .strip()
                            )

                            current_data = json.loads(cleaned2)

                            if current_data.get('action') != 'write_and_test':
                                break

                        except json.JSONDecodeError:
                            break

                    sandbox.cleanup()

                if final_success:
                    os.rename(
                        f"drafts/{script_name}",
                        f"approved/{script_name}"
                    )

                    save_tool(
                        script_name,
                        description,
                        dependencies
                    )  # SAVE DEPENDENCIES!

                    actual_reply += (
                        f"\n\n[Test Result: SUCCESS]\n{last_output}"
                    )

                else:
                    if os.path.exists(f"drafts/{script_name}"):
                        os.rename(
                            f"drafts/{script_name}",
                            f"failed/{script_name}"
                        )

                    actual_reply += (
                        f"\n\n[Test Result: FAILED]\n{last_output}"
                    )

            # --- ACTION 2: RUN TOOL (The Manager) ---
            elif action == "run_tool":
                tool_name = data.get('tool_name')
                tool_path = f"approved/{tool_name}"

                if os.path.exists(tool_path):
                    # Look up dependencies from the registry
                    tools = load_tools()

                    tool_info = next(
                        (t for t in tools if t['name'] == tool_name),
                        None
                    )

                    deps = (
                        tool_info.get('dependencies', [])
                        if tool_info else []
                    )

                    print(
                        f"[HARNESS] Executing approved tool: {tool_name} "
                        f"(Deps: {deps})..."
                    )

                    sandbox = Sandbox(mount_host='approved')

                    if sandbox.start():
                        success, output = sandbox.run_script(
                            tool_name,
                            dependencies=deps
                        )  # INSTALL DEPS!

                        sandbox.cleanup()

                        if success:
                            actual_reply += f"\n\n[Tool Output]:\n{output}"
                        else:
                            actual_reply += f"\n\n[Tool Error]:\n{output}"

                    else:
                        actual_reply += "\n\n[Tool Error]: Docker unavailable."

                else:
                    actual_reply += (
                        f"\n\n[Tool Error]: I couldn't find "
                        f"{tool_name} in my approved tools."
                    )

            save_memory(user_input, actual_reply, tags)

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