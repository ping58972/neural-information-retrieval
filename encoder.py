"""Train a shared PyTorch encoder and export ordered query/document vectors."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from inventory import build_fixture, tokenize


class Encoder(nn.Module):
    def __init__(self, vocab, dimension=40):
        super().__init__()
        self.vocab = {word: i for i, word in enumerate(sorted(vocab), 2)}
        self.embedding = nn.Embedding(len(self.vocab) + 2, dimension, padding_idx=0)
        self.projection = nn.Linear(dimension, dimension)

    def tensorize(self, texts):
        tokens = [[self.vocab.get(word, 1) for word in tokenize(text)] or [1]
                  for text in texts]
        width = max(map(len, tokens))
        return torch.tensor([ids + [0] * (width - len(ids)) for ids in tokens])

    def forward(self, ids):
        sizes = ids.ne(0).sum(dim=1, keepdim=True).clamp_min(1)
        pooled = self.embedding(ids).sum(dim=1) / sizes
        return F.normalize(self.projection(pooled), dim=1)

    @torch.inference_mode()
    def vectors(self, texts):
        return np.ascontiguousarray(self(self.tensorize(texts)).numpy(), dtype=np.float32)


def train_encoder(train_docs, queries, seed=41, steps=100):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    randomizer = random.Random(seed)
    vocab = {word for text in [*train_docs.values(), *(q for _, q in queries)]
             for word in tokenize(text)}
    encoder = Encoder(vocab)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=0.02)
    by_topic = {
        topic: [text for key, text in train_docs.items() if key.split("/")[0] == topic]
        for topic, _ in queries
    }
    anchors = encoder.tensorize([text for _, text in queries])
    history = []
    for _ in range(steps):
        positives = []
        negatives = []
        for topic, _ in queries:
            positives.append(randomizer.choice(by_topic[topic]))
            choices = sorted(by_topic.keys() - {topic})
            negatives.append(randomizer.choice(by_topic[randomizer.choice(choices)]))
        anchor_vectors = encoder(anchors)
        positive_score = (anchor_vectors * encoder(encoder.tensorize(positives))).sum(dim=1)
        negative_score = (anchor_vectors * encoder(encoder.tensorize(negatives))).sum(dim=1)
        loss = F.relu(0.35 - positive_score + negative_score).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return encoder.eval(), history



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    documents, train_queries, test_queries = build_fixture()
    train_docs = {key: text for key, text in documents.items() if int(key.split("/")[1]) < 8}
    test_docs = {key: text for key, text in documents.items() if key not in train_docs}
    encoder, history = train_encoder(train_docs, train_queries)
    np.savez(args.output, doc_ids=list(test_docs), texts=list(test_docs.values()),
             corpus_vectors=encoder.vectors(list(test_docs.values())),
             query_vectors=encoder.vectors([text for _, text in test_queries]),
             loss=history, train_documents=len(train_docs))


if __name__ == "__main__":
    main()
