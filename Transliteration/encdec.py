import torch
import torch.nn as nn
import torch.nn.init as init

class encoderBlock(nn.Module):
    def __init__(self, p, input_size, device):
        super().__init__()

        self.embedding = nn.Embedding(input_size, p.embedding_size).to(device)

        self.num_layers = p.num_layers
        
        self.dropout_layer = nn.Dropout(p.dropout)
        self.rnn_type = p.rnn_type
        self.bi_directional = p.bi_directional #check bidirectional
 
        self.hidden_neurons = p.hidden_neurons
        #list of available options for cells
        cells = {
                 "RNN": nn.RNN, 
                 "LSTM": nn.LSTM,
                 "GRU": nn.GRU
                 }
        #init cell
        self.cell = cells[p.rnn_type](input_size = p.embedding_size, 
                                    hidden_size = p.hidden_neurons, 
                                    num_layers = p.num_layers,
                                    batch_first = True,
                                    bidirectional = p.bi_directional,
                                    dropout = p.dropout #apply dropout
                                    ).to(device)
        
        self.embedding.weight.requires_grad = True

    def forward(self, x, encoder_hidden, encoder_state = None):

        embedded_in = self.dropout_layer(self.embedding(x))
        #print(f"intput {x.shape} embedded in {embedded_in.shape} hidden {encoder_hidden.shape} state {encoder_state.shape}")
        if self.rnn_type == 'LSTM':
            #since lstm has encoder state
            encoder_output, (encoder_hidden, encoder_state) = self.cell(embedded_in, (encoder_hidden, encoder_state))

        else:

            encoder_output, encoder_hidden = self.cell(embedded_in, encoder_hidden)

    
        if self.bi_directional:
            #have to combine information from both directions before passing to decoder
            hidden_split = torch.split(encoder_hidden, self.num_layers, dim=0)  
            encoder_hidden = torch.add(hidden_split[0], hidden_split[1]) / 2 

            output_split = torch.split(encoder_output, self.hidden_neurons, dim=2)
            encoder_output = torch.add(output_split[0], output_split[1]) 
            
            if self.rnn_type == 'LSTM':

                state_split = torch.split(encoder_state, self.num_layers, dim=0)  
                encoder_state = torch.add(state_split[0], state_split[1]) / 2


        return encoder_output, encoder_hidden, encoder_state


class decoderBlock(nn.Module):

    def __init__(self, p, output_size, device):

        super().__init__()

        self.embedding = nn.Embedding(output_size, p.embedding_size).to(device)

        self.num_layers = p.num_layers
        self.batch_size = p.batch_size
        
        self.dropout_layer = nn.Dropout(p.dropout)
        self.rnn_type = p.rnn_type

        self.hidden_neurons = p.hidden_neurons

        cells = {
                 "RNN": nn.RNN, 
                 "LSTM": nn.LSTM,
                 "GRU": nn.GRU
                 }
        #since we are receiving concatenated input
        input_size = p.embedding_size + p.hidden_neurons * self.num_layers
        
        self.cell = cells[p.rnn_type](input_size = input_size, 
                                    hidden_size = p.hidden_neurons, 
                                    num_layers = p.num_layers,
                                    batch_first = True,
                                    dropout = p.dropout
                                    ).to(device)


        self.decoder_linear_layer = nn.Linear(p.hidden_neurons, output_size).to(device)
        self.output = nn.Softmax(dim = 2).to(device) #Not applied here but in train function
        self.embedding.weight.requires_grad = True

    def forward(self, x, decoder_hidden, decoder_state = None):

        embedded = self.embedding(x) 
        #hidden state convert to input to decoder
        hidden2in = decoder_hidden.view(1, self.batch_size, self.num_layers*self.hidden_neurons)
        embedded_in = torch.cat((embedded, hidden2in.permute(1, 0, 2)),dim = 2)
        embedded_in = self.dropout_layer(embedded_in)

        if self.rnn_type == 'LSTM':
            output, (decoder_hidden, decoder_state) = self.cell(embedded_in, (decoder_hidden, decoder_state))
        
        else:
            output, decoder_hidden = self.cell(embedded_in, decoder_hidden)

        decoder_output = self.decoder_linear_layer(output)

        return decoder_output, decoder_hidden, decoder_state

class decoderAttention(nn.Module):
    def __init__(self, p, output_size, device):
        super().__init__()
        self.embedding = nn.Embedding(output_size, p.embedding_size).to(device)
        self.dropout_layer = nn.Dropout(p.dropout)
        self.hidden_neurons = p.hidden_neurons
        self.attention = Attention(p.hidden_neurons).to(device)
        self.rnn_type = p.rnn_type
        input_size = p.embedding_size + p.hidden_neurons
        cells = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}
        self.cell = cells[p.rnn_type](input_size=input_size, 
                                      hidden_size=p.hidden_neurons, 
                                      num_layers=p.num_layers,
                                      batch_first=True,
                                      dropout=p.dropout).to(device)
        
        self.decoder_linear_layer = nn.Linear(p.hidden_neurons, output_size).to(device)
        self.output = nn.Softmax(dim=2).to(device)
        self.embedding.weight.requires_grad = True

    def forward(self, x, decoder_hidden, decoder_state, encoder_outputs):
        embedded_in = self.embedding(x)
        context, ajt = self.attention(decoder_hidden[-1], encoder_outputs)
        attention_in = torch.cat((embedded_in, context), dim=2) #concatenated input
        decoder_input = self.dropout_layer(attention_in)
        
        if self.rnn_type == 'LSTM':
            output, (decoder_hidden, decoder_state) = self.cell(decoder_input, (decoder_hidden, decoder_state))
        else:
            output, decoder_hidden = self.cell(decoder_input, decoder_hidden)
        
        decoder_output = self.decoder_linear_layer(output)
        return decoder_output, decoder_hidden, decoder_state, ajt
#separate class for attention for more clarity
class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.U = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W = nn.Linear(hidden_size, hidden_size, bias=False)
        self.V = nn.Linear(hidden_size, 1, bias=False)
        
        # Apply Xavier initialization to the weights
        init.xavier_uniform_(self.U.weight)
        init.xavier_uniform_(self.W.weight)
        init.xavier_uniform_(self.V.weight)
    
    def forward(self, decoder_hidden, encoder_outputs):
        decoder_info = self.U(decoder_hidden).unsqueeze(1)
        context_info = self.W(encoder_outputs)
        sum_info = decoder_info + context_info
        activation = torch.tanh(sum_info)
        ejt = self.V(activation)
        ajt = nn.Softmax(dim=1)(ejt) #Attention scores
        context = torch.bmm(ajt.transpose(1, 2), encoder_outputs)
        return context, ajt
