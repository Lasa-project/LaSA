VIDEO_DESCRIPTION_PROMPT_CONCISE = """Describe the video clearly and concisely for a video-to-text retrieval task.
Focus on specific and factual visual content such as people, objects, actions, scenes, and events.
Avoid vague or emotional descriptions. Be as informative and discriminative as possible.
The description should help someone retrieve this video based on its unique visual content.
Keep it under 60 words.

For example:
"A man sings while driving a black car on a country road. The car's dashboard is visible." """

VIDEO_DESCRIPTION_PROMPT_DETAILED = """Generate a precise video description for retrieval tasks. Systematically detail:
 1) Subjects (humans/animals): quantity, demographics, apparel (colors/styles), spatial positions
 2) Objects: types, colors, sizes, spatial relationships
 3) Actions: specific body movements, object interactions
 4) Environment: architectural features, terrain types, weather conditions
 5) Time indicators: lighting, shadows, temporal markers.
 Exclude interpretations; focus on observable facts using concrete nouns/verbs.
 Prioritize distinctive attributes (e.g., neon pink hoodie, staggered book stacking). Keep under 80 words.
 For example:
"A man sings while driving a black car on a country road. The car's dashboard is visible."
 """

VIDEO_CAPTION_PROMPT = """
*Describe this video concisely and clearly. Your answer must include:

1.The type of scene (e.g., video game, interview, news broadcast, sports, etc.). If possible, state the exact game, show, or event.

2.Key visual details that identify the scene: people, clothing, actions, setting, and objects.

3.The main activity or event happening.

Focus on essential and distinctive details. Avoid redundancy or over-explaining the background.*"""
