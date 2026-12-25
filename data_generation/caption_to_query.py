CAPTION_TO_QUERY_PROMPT_V1 = """
You are a professional video content analyst. Extract 5 representative search queries (queries) from the given video caption with these requirements:

1. Each query should reflect a different key segment or the overall theme of the video.
2. Include specific details (e.g., objects, actions, colors) as well as broader context.
3. Keep each query between 10-35 words.
4. Avoid redundancy—ensure all 5 queries cover distinct aspects of the video.
5. Use natural, search-friendly phrasing.

Input caption:
{caption}

Output in this exact JSON format:
{{
  "queries": [
    "query1 (describes the opening segment)",
    "query2 (covers a key mid-video process)",
    "query3 (highlights a specific detail)",
    "query4 (another critical element)",
    "query5 (summarizes the full video)"
  ]
}}
"""

CAPTION_TO_QUERY_PROMPT_V2 = """
You are a video content captioning expert.
From the given video caption, generate 5 diverse and descriptive natural language queries that reflect different visual segments or scenes of the video.

Each query should:
1. Be a detailed **visual description** of what is happening in the scene, using natural, neutral third-person phrasing.
2. Mention specific **objects, people, actions, colors, emotions, or scenes** shown in the video.
3. Avoid phrases like "tutorial", "how to", "step-by-step", or "reveal".
4. Be **detailed** but **not repetitive**—each query should cover a different moment, object, or action.
5. Each query should be **between 12 to 35 words**, in full sentence form.
6. These queries will be used as **text input for a video-text retrieval model**, so they must be grounded in what is visually shown.

Input caption:
{caption}

Output in JSON format:
{{
  "queries": [
    "query1",
    "query2",
    "query3",
    "query4",
    "query5"
  ]
}}
"""

CAPTION_TO_QUERY_PROMPT_V3 = """
You are a professional video content analyst tasked with extracting 5 highly representative and moderately detailed search queries from the given video caption. The purpose of this task is to generate high-quality training data for improving video retrieval and recommendation systems, specifically for training VideoCLIP models by capturing relevant textual-visual associations.

1. Each query should reflect a different key segment or the overall theme of the video.
2. Include specific details (e.g., objects, actions, colors) as well as broader context.
3. Keep each query between 10-35 words.
4. Avoid redundancy—ensure all 5 queries cover distinct aspects of the video.
5. Use natural, search-friendly phrasing.

Input caption:
{caption}

Output in this exact JSON format:
{{
  "queries": [
    "query1 (describes the opening segment)",
    "query2 (covers a key mid-video process)",
    "query3 (highlights a specific detail)",
    "query4 (another critical element)",
    "query5 (summarizes the full video)"
  ]
}}"""
