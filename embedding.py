from openai import OpenAI

client = OpenAI()

text = "Coal mining in Singrauli"

response = client.embeddings.create(
    model="text-embedding-3-large",  # or text-embedding-3-small
    input=text
)

embedding = response.data[0].embedding
print(len(embedding))   # 3072 for large, 1536 for small
