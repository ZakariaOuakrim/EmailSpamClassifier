
import random

import numpy as np
import pandas as pd
from collections import Counter
import nltk
from nltk.corpus import stopwords
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


# Parsing

data=pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)


data["length"]=data["message"].apply(len)

# Analyser des messages

data["tokens"]=data["message"].str.lower().str.split()
all_words=[]

nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

data["filtered_tokens"] = data["tokens"].apply(
    lambda tokens: [
        word.strip(string.punctuation)
        for word in tokens
        if word.strip(string.punctuation) != ""
        and word.strip(string.punctuation) not in stop_words
    ]
)

for message in data["filtered_tokens"]:
    all_words.extend(message)
    
word_counts=Counter(all_words)
# print(word_counts.most_common(10))


# Contage separer

y = data["label"].map({"ham": 0, "spam": 1})

X_train_text, X_test_text, y_train, y_test = train_test_split(
    data["message"],
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)
X_train = torch.tensor(X_train.toarray(), dtype=torch.float32)
y_train = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
X_test = torch.tensor(X_test.toarray(), dtype=torch.float32)
y_test = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

num_pos = (y_train == 1).sum().item()
num_neg = (y_train == 0).sum().item()

pos_weight = torch.tensor([num_neg / num_pos])
print("Pos weight:", pos_weight.item())


class SpamClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(7668, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)

        return x



train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

model = SpamClassifier()

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 10

for epoch in range(epochs):
    perte_moy=0
    nb_batches=0
    for X_batch, y_batch in train_loader:

        outputs = model(X_batch)
        loss= criterion(outputs,y_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        perte_moy+=loss.item()
        nb_batches+=1
        
    perte_moy=perte_moy/nb_batches
    print(f"Epoch {epoch+1}/{epochs} - Loss: {perte_moy:.4f}")


model.eval()

for threshold in [0.5, 0.4, 0.3, 0.2]:
    
    with torch.no_grad():
        outputs = model(X_test)
        probabilities = torch.sigmoid(outputs)
        predictions = (probabilities >= threshold).float()
        correct = (predictions == y_test)
        accuracy = correct.float().mean().item()
        true_positive = (predictions == 1) & (y_test == 1)
        false_positive = (predictions == 1) & (y_test == 0)
        true_negative = (predictions == 0) & (y_test == 0)
        false_negative = (predictions == 0) & (y_test == 1)
        TP = true_positive.sum().item()
        FP = false_positive.sum().item()
        TN = true_negative.sum().item()
        FN = false_negative.sum().item()

        precision = TP / (TP + FP)
        recall = TP / (TP + FN)
    

    # print("threshold :  ",threshold)
    # print(f"Accuracy: {accuracy * 100:.2f}%")
    # print(f"Precision: {precision * 100:.2f}%")
    # print(f"Recall: {recall * 100:.2f}%")

    # f1 = 2 * (precision * recall) / (precision + recall)
    # print(f"F1-score: {f1 * 100:.2f}%")
    # print(f"TP: {TP}")
    # print(f"FP: {FP}")
    # print(f"TN: {TN}")
    # print(f"FN: {FN}")
    
    
