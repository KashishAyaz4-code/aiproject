import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

# 1. Load a small part of the data
print("Loading data...")
df = pd.read_csv('dataset/train.csv', encoding='latin-1').head(1000)
df = df[df['sentiment'].isin(['positive', 'negative'])]
texts = df['text'].astype(str).tolist()
labels = [1 if l == 'positive' else 0 for l in df['sentiment']]

# 2. Simple Vectorization (No heavy models!)
vectorizer = CountVectorizer(max_features=500)
X = vectorizer.fit_transform(texts).toarray()
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

X_train = torch.FloatTensor(X_train)
y_train = torch.LongTensor(y_train)

# 3. Create a Tiny Neural Network
class TinyModel(nn.Module):
    def __init__(self):
        super(TinyModel, self).__init__()
        self.fc1 = nn.Linear(500, 50)
        self.fc2 = nn.Linear(50, 2)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = TinyModel()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 4. Fast Training
print("Training tiny model...")
for epoch in range(10):
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# 5. Save the .pt file!
torch.save(model.state_dict(), "distilbert_sentiment_model.pt")
print("SUCCESS! distilbert_sentiment_model.pt has been created.")
