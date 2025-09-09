# CS6910-Assignment-3-RNN

Recurrent Neural Networks
### Files
- **train.py:** Cointains the code to train the model. Takes several hyperparameters as input arguments. Details given below
- **dataset.py:** Loads the dataset and preprocesses it
- **encdec.py:** Contains the encoder and decoder classes. It also includes the attention decoder code
- **evaluation.py:** Contains code to predict the output given validation/ test data. It also creates a csv file containing expected results and predicted results
- **train_sweep.py:** This file is exclusively to train the model using wandb sweeps
- **wandbConfigs.py:** Countains helper functions for wandb

### **Instructions to Run**
- Install the following libraries if not present in your system using the command `pip install library_name`
	- Pytorch - `torch`
	- Pandas - `pandas`
	- wandb - `wandb`
- Download the aksharantar dataset form https://drive.google.com/file/d/1tGIO4-IPNtxJ6RQMmykvAfY_B0AaLY5A/view?usp=drive_link
- After downloading the repository navigate to the folder. Enter proper path for the dataset in the `train.py` file. Then the training process can be started by executing the following command in the terminal:
	- `python train.py` 
- The file will be run with the best parameters.
- The file **train.py** takes a number of parameters enabling us to configure the neural network based on our requirements. The below table lists the possible configurations.

|           Name            | Default Value | Description                                                               |
| :-----------------------: | :-----------: | :------------------------------------------------------------------------ |
| `-wp`, `--wandb_project`  |       -       | Project name used to track experiments in Weights & Biases dashboard      |
|  `-we`, `--wandb_entity`  |       -       | Wandb Entity used to track experiments in the Weights & Biases dashboard. |
|      `-p`, `--path`       |     path      | Path of the dataset                                                       |
|     `-e`, `--epochs`      |      20       | Number of epochs to train neural network.                                 |
|    `-r`, `--rnn_type`     |     LSTM      | Type of RNN Cell used. Options = ['RNN', 'LSTM', 'GRU']                   |
|   `-nl`, `--num_layers`   |       2       | Number of layers                                                          |
|     `-bi`, `--bidir`      |     True      | Bi-Directional RNN cell. Options = [True, False]                          |
| `-em`, `--embedding_size` |      128      | Input Embedding Size                                                      |
| `-n`, `--hidden_neurons`  |     1024      | Number of neurons in the RNN Cell                                         |
|    `-dr`, `--dropout`     |      0.4      | Value of dropout                                                          |
|   `-b`, `--batch_size`    |      128      | Batch size used to train neural network                                   |
|       `-wd`, `--l2`       |    0.0001     | Weight Decay Value                                                        |
|     `-lr`, `--learn`      |     0.001     | Learning rate used to optimize model parameters                           |
|    `-at, --attention`     |     True      | Use attention. Options = [True, False]                                    |
