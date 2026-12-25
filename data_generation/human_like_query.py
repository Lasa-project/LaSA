HUMAN_LIKE_QUERY_PROMPT = """You are rewriting short video captions into realistic user-style descriptions for a video search system.

Each caption is a direct factual description of what happens in a video.
Now, rewrite it as if a real person were describing the video casually or searching for it online.
The rewritten version should:
- Keep the same **main idea**, but express it in a **more human, conversational, or emotional way**.
- Add some **extra, loosely related context**, personal opinions, or scene-setting details that a person might naturally include.
- Make the rewritten text **less direct and more natural**, as if someone is talking, not labeling.
- Avoid commands or questions like “Show me” or “Find”.
- Avoid being too short; make it slightly **longer and richer** than the original.

Output strictly in JSON format:
{{
  "original_caption": "string",
  "human_query": "string"
}}

Now rewrite naturally and with extra context:
Caption: {}
"""
