from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load the model (downloads ~90MB on first run, cached after)
model = SentenceTransformer('all-MiniLM-L6-v2')

# Your two pieces of text
text_a = "software engineer Python machine learning"
text_b = "ML engineer who builds models in Python"

# Step 1: convert text → vectors
embedding_a = model.encode([text_a])
embedding_b = model.encode([text_b])

# Step 2: measure the angle between the two vectors
score = cosine_similarity(embedding_a, embedding_b)[0][0]

print(f"Similarity score: {score:.2f}")