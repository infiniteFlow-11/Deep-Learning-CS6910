import argparse
import torch
from torch import optim
import wandb
import random
import torch.nn as nn

from dataset import aksharantarDataModule
from wandbConfigs import wandbconfig
from encdec import encoderBlock, decoderBlock, decoderAttention
from evaluation import Evaluation

sweep_configs = {
    "name": "Attention Sweep",
    'method' : 'grid',
    'metric' : { 'goal' : 'maximize',
    'name' : 'validation_accuracy'},
    'parameters':{
        'batch_size' : {'values' : [128, 256]},
        'embedding_size' : {'values' : [128]},
        'num_layers' : {'values' : [2]},
        'hidden_neurons' : {'values' : [1024]},
        'rnn_type' : {'values' : ['LSTM']},
        'bi_directional' : {'values' : [True]},
        'attention' : {'values' : [True]},
        'epochs' : {'values' : [10]},
        'weight_decay' : {'values' : [0.0001]},
        'dropout' : {'values' : [0.2, 0.3, 0.4]},
        'learning_rate' : {'values' : [0.001]}
    }
}

hyperparameter_defaults = dict()

def train():

    wandb.init(config=hyperparameter_defaults, project="RNN and Transformers", entity="cs23s011")
    
    p = wandb.config
    sweep_name = wandbconfig.sweep_name(p)
    wandb.run.name = sweep_name
    data = aksharantarDataModule("/content/drive/MyDrive/aksharantar_sampled/tam/")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    encoder = encoderBlock(p, len(data.english_letters), device).to(device)

    if p.attention:
        decoder = decoderAttention(p, len(data.tamil_letters), device).to(device)
    else:
        decoder = decoderBlock(p, len(data.tamil_letters), device).to(device)

    encoder_optimizer = optim.Adam(encoder.parameters(),lr = p.learning_rate, weight_decay=p.weight_decay)
    decoder_optimizer  = optim.Adam(decoder.parameters(),lr = p.learning_rate, weight_decay=p.weight_decay)

    for e in range(p.epochs):

        print(e)
        total_loss = 0
        total_acc = 0

        bs = p.batch_size
        rev_tamil_dict = {value: key for key, value in data.tamil_letters.items()}
        for d in range(0,len(data.eng_train),bs):
            loss = 0
            encoder_optimizer.zero_grad()
            decoder_optimizer.zero_grad()
            #print(f"Input shape {data.eng_train.shape}")
            english_words = data.eng_train[d : d + bs].to(device)
            directions = 2 if p.bi_directional else 1

            encoder_hidden = torch.zeros(directions*p.num_layers, bs, p.hidden_neurons).to(device)
            encoder_state = None
            
            if p.rnn_type == 'LSTM':

                    encoder_state = torch.zeros(directions*p.num_layers, bs, p.hidden_neurons).to(device)

            encoder_output, encoder_hidden, encoder_state = encoder(english_words, encoder_hidden, encoder_state)
            decoder_input = torch.zeros(bs, 1, dtype=torch.long).to(device)



            logits = []
            predictions = []

            decoder_hidden = encoder_hidden
            decoder_state = encoder_state

            use_tf = True if random.random() < 0.5 else False

            for i in range(data.train_tam_max):
                if p.attention:
                    decoder_output, decoder_hidden, decoder_state, attention = decoder(decoder_input, decoder_hidden, decoder_state, encoder_output)
                else:
                    decoder_output, decoder_hidden, decoder_state = decoder(decoder_input, decoder_hidden, decoder_state)
            
                logits.append(decoder_output)
                prediction = torch.argmax(decoder.output(decoder_output), dim=2)
                
                predictions.append(prediction)

                if use_tf:
                    decoder_input = data.tamil_train[d : d+bs,i].to(device).resize(bs,1)
                else:
                    decoder_input = prediction


            # Concatenate logits along the sequence dimension
            concatenated_logits = torch.cat(logits, dim=1).to(device)

            # Resize the tensor to the desired shape
            all_logits = concatenated_logits.view(data.train_tam_max * bs, len(data.tamil_letters))

            # Define the loss function
            criterion = nn.CrossEntropyLoss(reduction='sum')

            # Reshape target tensor
            targets = data.tamil_train[d : d+bs].reshape(-1).to(device)

            # Compute the loss
            loss = criterion(all_logits, targets)

            with torch.no_grad():
                total_loss += loss.item()
            loss.backward(retain_graph = True)

            #Clip norm to prevent gradients form blowing up
            torch.nn.utils.clip_grad_norm_(encoder.parameters(),max_norm = 1)
            torch.nn.utils.clip_grad_norm_(decoder.parameters(),max_norm = 1)

            predictions = torch.cat(predictions, dim = 1).to(device)

            total_acc += Evaluation.accuracy(data.tamil_train[d : d+bs].to(device),predictions)

            encoder_optimizer.step()
            decoder_optimizer.step()



        training_loss = total_loss/(len(data.tamil_train)*data.train_tam_max)
        training_accuracy = (total_acc/len(data.tamil_train)) * 100
 
        validation_loss,validation_accuracy = Evaluation.evaluate(data.eng_val, data.tamil_val, encoder, decoder, p, device, False, rev_tamil_dict, data.val_tam_max)
        validation_loss = validation_loss/(len(data.tamil_val)*data.val_tam_max)

        test_loss, test_accuracy = Evaluation.evaluate(data.eng_test, data.tamil_test, encoder, decoder, p, device, True, rev_tamil_dict, data.test_tam_max)
        test_loss = test_loss/(len(data.tamil_test)*data.test_tam_max)

        wandb.log({'training_accuracy' : training_accuracy, 'training_loss' : training_loss, 'validation_accuracy' : validation_accuracy, 'validation_loss' : validation_loss,'test_accuracy' : test_accuracy, 'test_loss' : test_loss,'epoch':e+1})
    #print(f"predictions is {predictions[-1]} last data {data.tamil_train[-1]}")
    wandb.finish()

if __name__ == "__main__":
    sweep_id = wandb.sweep(sweep_configs, entity="cs23s011", project="RNN and Transformers")
    wandb.agent(sweep_id, function=train, count=6)