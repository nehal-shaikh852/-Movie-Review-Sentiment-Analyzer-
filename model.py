import torch
import torch.nn as nn
import joblib

class RNN(nn.Module):
    def __init__(self, input_size, hidden_size = 182, hidden_layer = 1):
        super().__init__()

        self.hidden_size = hidden_size
        self.hidden_layer = hidden_layer 

        self.rnn = nn.RNN(
            input_size, hidden_size, 
            hidden_layer, batch_first = True
        )

        self.fc_layer = nn.Linear(
            hidden_size , 1  ##  (input, output)
        )
    def forward(self, x):
        h0 = torch.zeros(self.hidden_layer, x.size(0), self.hidden_size)
        output, _ = self.rnn(x, h0)
        output = self.fc_layer(output[:, -1, :])   

        return output
    

## Load the model 

vectorizer = joblib.load("model/vectorizer.pkl")

model = RNN(input_size=5000)
model.load_state_dict(torch.load("model/rnn-model.pth"))
model.eval()



def predict(text):

    x = vectorizer.transform([text]).toarray()

    x = torch.FloatTensor(x)

    x = x.unsqueeze(1)

    with torch.no_grad():

        output = model(x)

        prob = torch.sigmoid(output)

    if prob.item() >= 0.5:
        return "😊 Positive", prob.item()
    else:
        return "😞 Negative", 1 - prob.item()
        