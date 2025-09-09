import torch
import torch.nn as nn
import pandas as pd

class Evaluation():

    def accuracy(targets,predictions):

        count = 0
        for x in range(len(targets)):
            if(torch.equal(targets[x],predictions[x])):
                count += 1
        return count

    def create_csv(targets, predictions, rev_tamil_dict, df):
    
        target_words = []
        predicted_words = []

        for x in range(len(predictions)):
            target = [rev_tamil_dict[y.item()] for y in targets[x] if y != 1]
            predicted = [rev_tamil_dict[y.item()] for y in predictions[x] if y != 1]

            target_words.append("".join(target).split("<eow>")[0])
            predicted_words.append("".join(predicted).split("<eow>")[0])

        new_df = pd.DataFrame({'Target': target_words, 'Predicted': predicted_words})
        df = pd.concat([df, new_df], ignore_index=True)
        return df

    def evaluate(eng_word, tamil_word, encoder, decoder, p, device, is_test, rev_tamil_dict, tam_word_len):
        
        bs = p.batch_size
        out_len = len(rev_tamil_dict)

        word_acc = 0
        word_loss = 0
        
        #print("in eval =")
        #print(f"eng word {eng_word.shape} bs is {bs}")
        with torch.no_grad():
            df = pd.DataFrame()
            for d in range(0, len(eng_word), bs):
                english_words = eng_word[d : d+bs].to(device)

                directions = 2 if p.bi_directional else 1
        
                encoder_hidden = torch.zeros(directions*p.num_layers, bs, p.hidden_neurons).to(device)
                encoder_state = None

                if p.rnn_type == 'LSTM':

                    encoder_state = torch.zeros(directions*p.num_layers, bs, p.hidden_neurons).to(device)

                encoder_output, encoder_hidden, encoder_state = encoder(english_words, encoder_hidden, encoder_state)
                decoder_input = torch.zeros(bs, 1, dtype=torch.long).to(device)

                #print(f"Before decoder encoder_output {encoder_output.shape} encoder_hidden {encoder_hidden.shape} encoder_state {encoder_state.shape}")
                #print(f"Decoder in {decoder_input.shape}")

                logits = []
                predictions = []

                decoder_hidden = encoder_hidden
                decoder_state = encoder_state

                for _ in range(tam_word_len):
                    if p.attention:
                        decoder_output, decoder_hidden, decoder_state, attn = decoder(decoder_input, decoder_hidden, decoder_state, encoder_output)
                    else:
                        decoder_output, decoder_hidden, decoder_state = decoder(decoder_input, decoder_hidden, decoder_state)
                
                    logits.append(decoder_output)
                    prediction = torch.argmax(decoder.output(decoder_output), dim=2)
                    decoder_input = prediction
                    predictions.append(prediction)

           
                # Concatenate logits along the sequence dimension
                concatenated_logits = torch.cat(logits, dim=1).to(device)

                # Resize the tensor to the desired shape
                all_logits = concatenated_logits.view(tam_word_len * bs, len(rev_tamil_dict))

                # Define the loss function
                criterion = nn.CrossEntropyLoss(reduction='sum')

                # Reshape target tensor
                targets = tamil_word[d : d+bs].reshape(-1).to(device)

                # Compute the loss
                loss = criterion(all_logits, targets)
                with torch.no_grad():
                    word_loss += loss.item()

                predictions = torch.cat(predictions, dim = 1).to(device)

                word_acc += Evaluation.accuracy(tamil_word[d : d+bs].to(device),predictions)

                if is_test:
                  
                    df = Evaluation.create_csv(tamil_word[d : d+bs], predictions, rev_tamil_dict ,df)
            df.to_excel('output.xlsx')
            print(f"Word acc {word_acc}")
            return word_loss, (word_acc/len(tamil_word))*100
        

        


