from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:1235/v1",
    api_key="lm-studio-api-key",
)

response = client.chat.completions.create(
    model="nvidia/nemotron-3-nano-4b",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"}
    ],
    temperature=1.0
)
print(response.choices[0].message.content)