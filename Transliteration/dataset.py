import pandas as pd
import torch


class aksharantarDataModule():
    def __init__(self, data_dir):
        #Load Data
        self.data_path = data_dir
        self.train_csv = pd.read_csv(self.data_path + "tam_train.csv",header = None)
        self.val_csv = pd.read_csv(self.data_path + "tam_valid.csv",header = None)
        self.test_csv = pd.read_csv(self.data_path + "tam_test.csv",header = None)
        #obtain max values
        self.train_eng_max, self.train_tam_max = self.train_csv[0].str.len().max()+1, self.train_csv[1].str.len().max()+1
        self.val_eng_max, self.val_tam_max = self.val_csv[0].str.len().max()+1, self.val_csv[1].str.len().max()+1
        self.test_eng_max, self.test_tam_max = self.test_csv[0].str.len().max()+1, self.test_csv[1].str.len().max()+1
        #init dictionaries
        self.english_letters = {'<sow>': 0, '<pad>': 1, '<eow>': 2}
        self.tamil_letters = {'<sow>': 0, '<pad>': 1, '<eow>': 2}
        #populate dicts
        self.create_dictionary(self.train_csv)
        self.create_dictionary(self.val_csv)
        self.create_dictionary(self.test_csv)
        #create data tensors. Flags are used to distinguish bw type of data
        self.tamil_train, self.eng_train =  self.tensor_data(self.train_csv, 'T')
        self.tamil_val, self.eng_val =  self.tensor_data(self.val_csv, 'V')
        self.tamil_test, self.eng_test =  self.tensor_data(self.test_csv, 'E')

    def create_dictionary(self, data):

        #iterate through each word each letter. Then convert to number
        t_char = len(self.tamil_letters)
        for tamil_word in data[1]:
            for tamil_char in tamil_word:
                if tamil_char not in self.tamil_letters:
                    self.tamil_letters[tamil_char] = t_char
                    t_char += 1
                else:
                    continue
        
        e_char = len(self.english_letters)
        for eng_word in data[0]:
            for eng_char in eng_word:
                if eng_char not in self.english_letters:
                    self.english_letters[eng_char] = e_char
                    e_char += 1
                else:
                    continue

    
    def tensor_data(self, data, type):
        #convert to tensor by also appending padding chars upto max lenght
        tamil_data = []
        for tamil_word in data[1]:
            tensor_word = []
            for w in tamil_word:
                tensor_word.append(self.tamil_letters[w])
            tensor_word.append(self.tamil_letters['<eow>'])
            if type == 'T':
                tensor_word.extend([self.tamil_letters['<pad>']] * (self.train_tam_max - len(tensor_word)))
            elif type == 'V':
                tensor_word.extend([self.tamil_letters['<pad>']] * (self.val_tam_max - len(tensor_word)))
            elif type == 'E':
                tensor_word.extend([self.tamil_letters['<pad>']] * (self.test_tam_max - len(tensor_word)))
            
            tamil_data.append(tensor_word)

        english_data = []
        for eng_word in data[0]:
            tensor_word = []
            for w in eng_word:
                tensor_word.append(self.english_letters[w])
            tensor_word.append(self.tamil_letters['<eow>'])
            if type == 'T':
                tensor_word.extend([self.tamil_letters['<pad>']] * (self.train_eng_max - len(tensor_word)))
            elif type == 'V':
                tensor_word.extend([self.tamil_letters['<pad>']] * (self.val_eng_max - len(tensor_word)))
            elif type == 'E':
                tensor_word.extend([self.tamil_letters['<pad>']] * (self.test_eng_max - len(tensor_word)))
            
            english_data.append(tensor_word)

        return torch.tensor(tamil_data), torch.tensor(english_data)

