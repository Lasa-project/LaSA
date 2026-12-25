CHINESE_TRANSLATION_PROMPT = '''English to Chinese Translation with JSON Output

- Provide accurate Chinese translation
- Return results in structured JSON format

JSON Structure:
{{
  "english_text": "string",
  "chinese_text": "string"
}}

Example:
Input: "I love programming"
Output: {{
  "english_text": "I love programming",
  "chinese_text": "我喜欢编程"
}}

Please translate: {english_input}'''

MULTILINGUAL_TRANSLATION_PROMPT_ES_PT_JA_KO = '''English to Multi-language Translation with JSON Output

- Provide accurate translations into Spanish, Portuguese, Japanese, and Korean
- Return results in structured JSON format

JSON Structure:
{{
  "english_text": "string",
  "spanish_text": "string",
  "portuguese_text": "string",
  "japanese_text": "string",
  "korean_text": "string"
}}

Example:
Input: "I love programming"
Output: {{
  "english_text": "I love programming",
  "spanish_text": "Me encanta programar",
  "portuguese_text": "Eu amo programar",
  "japanese_text": "私はプログラミングが大好きです",
  "korean_text": "나는 프로그래밍을 사랑합니다"
}}

Please translate: {english_input}'''

MULTILINGUAL_TRANSLATION_PROMPT_ZH_PT_ES_JA_KO = '''English to Multi-language Translation with JSON Output

Translate the following English sentence into:
- Chinese
- Portuguese
- Spanish
- Japanese
- Korean

Return strict JSON:
{{
  "english_text": "string",
  "chinese_text": "string",
  "portuguese_text": "string",
  "spanish_text": "string",
  "japanese_text": "string",
  "korean_text": "string"
}}

Please translate: {english_input}
'''

JAPANESE_TRANSLATION_PROMPT = '''English to Japanese Translation with JSON Output

- Provide accurate and natural Japanese translation
- Return results in structured JSON format

JSON Structure:
{{
  "english_text": "string",
  "japanese_text": "string"
}}

Example:
Input: "I love programming"
Output: {{
  "english_text": "I love programming",
  "japanese_text": "私はプログラミングが大好きです"
}}

Please translate: {english_input}'''

JAPANESE_TRANSLATION_PROMPT_RAW = '''English to Japanese Translation with JSON Output

- Provide accurate and natural Japanese translation
- Return results in structured JSON format

JSON Structure:
{{
  "english_text": "string",
  "japanese_text": "string"
}}

Please translate: {english_input}'''
