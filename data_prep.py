from datasets import load_dataset
import string
import torch
import os

ds = load_dataset("imdb")

all_reviews = list(ds["train"]["text"]) + list(ds["test"]["text"])
text = "\n".join(all_reviews)
text = text.replace("<br />", " ")
allowed = set(string.ascii_letters + string.digits + string.punctuation + " \n")
text = "".join(c for c in text if c in allowed)

with open("input.txt", "w", encoding="utf-8") as f:
    f.write(text)


chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch : i for i, ch in enumerate(chars)}
itos = {i : ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(l):
    return "".join(itos[i] for i in l)

data = torch.tensor(encode(text), dtype=torch.long)

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

os.makedirs("artifacts", exist_ok=True)
torch.save(train_data, "artifacts/train_data.pt")
torch.save(val_data, "artifacts/val_data.pt")
torch.save({"stoi" : stoi, "itos" : itos}, "artifacts/vocab.pt")
print("saved artifacts")

block_size = 256.
batch_size = 64

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i+block_size] for i in ix])
    y = torch.stack([d[i+1:i+block_size+1] for i in ix])
    return x, y


