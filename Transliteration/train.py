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


def train(wandb_configs, args):
    '''
    This is the function responsible for training. Loads the data and trains the model. It also computes loss and accuracies
    '''

    #Form wandb run name
    run_name = wandbconfig.run_name(wandb_configs)
    wandb.init(config=wandb_configs, project=args.wandb_project, entity=args.wandb_entity, name=run_name)
    
    p = wandb.config

    #Create data set object
    data = aksharantarDataModule(args.path)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    encoder = encoderBlock(p, len(data.english_letters), device).to(device)

    #Call appropriate decoder classes 
    if p.attention:
        decoder = decoderAttention(p, len(data.tamil_letters), device).to(device)
    else:
        decoder = decoderBlock(p, len(data.tamil_letters), device).to(device)


    encoder_optimizer = optim.Adam(encoder.parameters(),lr = p.learning_rate, weight_decay=p.weight_decay)
    decoder_optimizer  = optim.Adam(decoder.parameters(),lr = p.learning_rate, weight_decay=p.weight_decay)

    for e in range(p.epochs):

        total_loss = 0
        total_acc = 0

        bs = p.batch_size
        rev_tamil_dict = {value: key for key, value in data.tamil_letters.items()}

        for d in range(0,len(data.eng_train),bs):
            

            loss = 0

            encoder_optimizer.zero_grad()
            decoder_optimizer.zero_grad()
            
            #Slice the portion of data based on batch size and current step
            english_words = data.eng_train[d : d + bs].to(device)
            directions = 2 if p.bi_directional else 1


            #Initialize encoder variables
            encoder_hidden = torch.zeros(directions*p.num_layers, bs, p.hidden_neurons).to(device)
            encoder_state = None
            
            if p.rnn_type == 'LSTM':
                    #Since only LSTM needs encoder state other two will have None
                    encoder_state = torch.zeros(directions*p.num_layers, bs, p.hidden_neurons).to(device)


            encoder_output, encoder_hidden, encoder_state = encoder(english_words, encoder_hidden, encoder_state)
            #First input to the decoder will be all zeros as it is <sow>
            decoder_input = torch.zeros(bs, 1, dtype=torch.long).to(device)

            decoder_hidden = encoder_hidden
            decoder_state = encoder_state

            logits = []
            predictions = []

            use_tf = True if random.random() < 0.5 else False #decide teacher forcing

            for i in range(data.train_tam_max):
                if p.attention:
                    decoder_output, decoder_hidden, decoder_state, attn = decoder(decoder_input, decoder_hidden, decoder_state, encoder_output)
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
    wandb.finish()

if __name__ == "__main__":

	# Create an argument parser
    parser = argparse.ArgumentParser(description='train.py')

	# Tunable parameters as external arguments
    parser.add_argument('-wp', '--wandb_project', default="RNN and Transformers", help="Project name used to track experiments in Weights & Biases dashboard")
    parser.add_argument('-we', '--wandb_entity', default="cs23s011", help="Wandb Entity used to track experiments in the Weights & Biases dashboard")
    parser.add_argument('-p', '--path', default="/content/drive/MyDrive/aksharantar_sampled/tam/", help="Path of the dataset")
    parser.add_argument('-e', '--epochs', default=20, help="Number of epochs to train neural network")
    parser.add_argument('-r', '--rnn_type', default='LSTM', help="Type of RNN Cell used. Options = ['RNN', 'LSTM', 'GRU']")
    parser.add_argument('-nl', '--num_layers', default=2, help="Number of layers in an encoder block")
    parser.add_argument('-bi', '--bidir', default=True, help="Bi-Directional RNN cell. Options = [True. False]")
    parser.add_argument('-b', '--batch_size', default=128, help="Batch size used to train neural network")
    parser.add_argument('-em', '--embedding_size', default=128, help="Input Embedding Size")
    parser.add_argument('-lr', '--learn', default=0.001, help="Learning rate used to optimize model parameters")
    parser.add_argument('-n', '--hidden_neurons', default=1024, help="Number of neurons in the RNN Cell")
    parser.add_argument('-dr', '--dropout', default=0.4, help="Value of dropout")
    parser.add_argument('-wd', '--l2', default=0.0001, help="Weight Decay Value")
    parser.add_argument('-at', '--attention', default=True, help="Use attention. Options = [True, False]")

	# Parse the input arguments
    args = parser.parse_args()

    wandb_configs = wandbconfig.set_configs(args)

    train(wandb_configs, args)