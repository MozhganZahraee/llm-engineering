import torch
from transformers import AutoTokenizer

# load a pretrained tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "openai-community/gpt2"
    
)

# Define the input sentence
text = "Why did the AI break up with its girlfriend? It had too many parameters and not enough commitment."

#Split the text into tokens
tokens =tokenizer.tokenize(text)

# Convert text into token IDs
token_ids = tokenizer.encode(text)

#Convert token IDs into a tensor
input_ids = torch.tensor([token_ids])

#DEfine embedding layer

vocab_size = len(tokenizer)
embedding_dim = 8

torch.manual_seed(42)

embedding_layer = torch.nn.Embedding(
    vocab_size,
    embedding_dim
)
# Retrieve token embeddings
embeddings = embedding_layer(input_ids)

#Display the results
print("Original text:", text)
print("Tokens:", tokens)
print("Token IDs:", token_ids)
print("Vocabulary size:", vocab_size)

print("\nInput tensor:")
print(input_ids)

print("\nInput shape:", input_ids.shape)

print("\nEmbedding vectors:")
print(embeddings)

print("\nEmbedding shape:", embeddings.shape)

# 9. Convert token IDs back into text
decoded_text = tokenizer.decode(token_ids)

print("\nDecoded text:", decoded_text)


