# Todo: modify the bigram model to use self attention instead of a lookup table. 
import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 8 # how many independent sequences will we process in parallel?
block_size = 64 # what is the maximum context length for predictions?
em_size = 96
n_layer = 6 
head_size = 16
n_head = 6
max_iters = 5000
eval_interval = 300
learning_rate = 3e-4
drop_out = 0.2
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
# ------------

torch.manual_seed(1337)

# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# Train and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(em_size, head_size, bias=False) 
        self.query = nn.Linear(em_size, head_size, bias=False)
        self.value = nn.Linear(em_size, head_size, bias=False)
        self.dropout = nn.Dropout(drop_out)
    def forward(self, x):
        B, T, C = x.shape
        
        k = self.key(x) # (B, T, head_size)
        q = self.query(x) # (B, T, head_size)
        v = self.value(x) # (B, T, head_size)

        wei = q @ k.transpose(-2, -1) / head_size ** 0.5  # (B, T, T)
        tril = torch.tril(torch.ones(T, T))
        wei = wei.masked_fill(tril==0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        out = wei @ v # (B, T, T) @ (B, T, head_size) -> (B, T, head_size)
        return out


class MultiheadAttention(nn.Module):
    def __init__(self, n_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_heads)])
        # A linear projection ensure the communication between different heads
        self.proj = nn.Linear(em_size, em_size)
        self.dropout = nn.Dropout(drop_out)
        
    def forward(self, x):
        x = torch.cat([head(x) for head in self.heads], dim=-1)
        x = self.dropout(self.proj(x))
        return x


class FeedForward(nn.Module):
    def __init__(self, em_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(em_size, em_size * 4),
            nn.ReLU(),
            nn.Linear(em_size * 4, em_size),
            nn.ReLU(),
            nn.Dropout(drop_out) 
        )
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, em_size, n_head):
        super().__init__()
        self.sa_heads = MultiheadAttention(n_head, em_size//n_head)
        self.ffw = FeedForward(em_size)
        self.ln1 = nn.LayerNorm(em_size)
        self.ln2 = nn.LayerNorm(em_size)

    def forward(self, x):
        x = x + self.sa_heads(self.ln1(x))
        return x + self.ffw(self.ln2(x))
        

# super simple bigram model
class SALanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, em_size)
        self.pos_embedding_table = nn.Embedding(block_size, em_size)
        self.lm_head = nn.Linear(em_size, vocab_size)
        # self.sa_head = Head(em_size)
        # self.sa_heads = MultiheadAttention(4, em_size//4)
        self.ffw = FeedForward(em_size)
        self.blocks = nn.Sequential(*[Block(em_size, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(em_size) 

    def forward(self, idx, targets=None):
        B, T = idx.shape
        token_embedding = self.token_embedding_table(idx) # (B, T, C)
        pos_embedding = self.pos_embedding_table(torch.arange(T, device=device)) # (T, C)
        x = token_embedding + pos_embedding # (B, T, C)
        # out = self.sa_head(x) # (B, T, head_size)
        out = self.blocks(x)
        out = self.ln_f(out)
        logits = self.lm_head(out) #(B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            idx_con = idx[: , -block_size:]
            # get the predictions
            logits, loss = self(idx_con)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = SALanguageModel()
m = model.to(device)

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# generate from the model
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
