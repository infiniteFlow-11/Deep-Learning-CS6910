# Files

- **train.py** : 
	- General outline of training execution.
	- Various parameters of training can be passed as input during execution of train.py
- **train_sweep.py** : 
	- Code exclusively for creating sweeps in wandb.
	- Logic is similar to train.py.
-  **FashionNet.py** :
	- Defines the structure of the Neural Network.
	- Initialize the parameters
-  **Propagations.py** :
	- Forward and Backward propagation logic.
- **Activations.py** :
	- Activation and Gradient of Activation values of inputs based on given activation function
- **Optimization.py**
	- Logic for updating parameters using different optimizers.
- **Loss.py**
	- Calculate loss and Gradient of loss functions.
- **WandbHelp.py** :
	- Construct sweep/ run name.
	- Construct dictionary object from arguments given by user during execution of train.py.
- **question1.py** : 
	- Answer for Question 1.

# Instructions to Run

- Install the following libraries if not present in your system using the command `pip install library_name`
	- numpy
	- keras
	- wandb
- The training process can be started by executing the following command in the terminal:
	- `python train.py`
- The file train.py takes a number of parameters enabling us to configure the neural network based on our requirements. The below table lists the possible configurations.

|             Name             | Default Value | Description                                                               |
| :--------------------------: | :-----------: | :------------------------------------------------------------------------ |
|   `-wp`, `--wandb_project`   | myprojectname | Project name used to track experiments in Weights & Biases dashboard      |
|   `-we`, `--wandb_entity`    |    myname     | Wandb Entity used to track experiments in the Weights & Biases dashboard. |
|      `-d`, `--dataset`       | fashion_mnist | choices:  ["mnist", "fashion_mnist"]                                      |
|       `-e`, `--epochs`       |      20       | Number of epochs to train neural network.                                 |
|     `-b`, `--batch_size`     |      32       | Batch size used to train neural network.                                  |
|        `-l`, `--loss`        | cross_entropy | choices:  ["mean_squared_error", "cross_entropy"]                         |
|     `-o`, `--optimizer`      |     adam      | choices:  ["sgd", "momentum", "nag", "rmsprop", "adam", "nadam"]          |
|   `-lr`, `--learning_rate`   |     0.001     | Learning rate used to optimize model parameters                           |
|      `-m`, `--momentum`      |      0.5      | Momentum used by momentum and nag optimizers.                             |
|      `-beta`, `--beta`       |      0.5      | Beta used by rmsprop optimizer                                            |
|     `-beta1`, `--beta1`      |      0.9      | Beta1 used by adam and nadam optimizers.                                  |
|     `-beta2`, `--beta2`      |     0.999     | Beta2 used by adam and nadam optimizers.                                  |
|     `-eps`, `--epsilon`      |     1e-8      | Epsilon used by optimizers.                                               |
|   `-w_d`, `--weight_decay`   |    0.0005     | Weight decay used by optimizers.                                          |
|   `-w_i`, `--weight_init`    |    Xavier     | choices:  ["random", "Xavier"]                                            |
|    `-nhl`, `--num_layers`    |       3       | Number of hidden layers used in feedforward neural network.               |
|    `-sz`, `--hidden_size`    |      128      | Number of hidden neurons in a feedforward layer.                          |
|     `-a`, `--activation`     |     tanh      | choices:  ["identity", "sigmoid", "tanh", "ReLU"]                         |
| `-oa`, `--output_activation` |    softmax    | Activation function used in output layer                                  |
- Suppose we want to execute train.py with 'ReLU' activation function we can choose any of the below two commands
	- `python train.py -a ReLU`
	- `python train.py --activation ReLU`
- The default values are set to the parameter values which give the best validation accuracy
<br>
