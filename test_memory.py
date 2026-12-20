from rank_bm25 import BM25Okapi

# ==========================================
# 1. THE FAKE MEMORY (Long-term storage)
# ==========================================
past_memories = [
    "I like to eat apples and bananas.",
    "The ESP32 chip connects to the computer via a serial port.",
    "My name is Victor and I study optometry at the university.",
    "To connect the Arduino board, you need a USB cable and the right driver."
]

# ==========================================
# 2. THE CHOPPING (Tokenization)
# ==========================================
# BM25 doesn't read sentences. It reads lists of words.
# .split(" ") chops the sentences at every space.
tokenized_memories = [memory.split(" ") for memory in past_memories]

# We hand the chopped memories to the BM25 engine
bm25_engine = BM25Okapi(tokenized_memories)

# ==========================================
# 3. THE SEARCH
# ==========================================
# The user asks a question
user_prompt = "How do I connect the chip?"

# We chop the user's prompt too
tokenized_prompt = user_prompt.split(" ")

# Ask the engine to find the top 1 matching memory
top_match = bm25_engine.get_top_n(tokenized_prompt, past_memories, n=1)

print(f"User asked: '{user_prompt}'")
print(f"BM25 found this memory: '{top_match[0]}'")