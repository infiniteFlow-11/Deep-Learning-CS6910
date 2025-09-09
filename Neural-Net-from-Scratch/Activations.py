import numpy as np

class activations():
    """
    This class compute the activations and the gradient of activations
    
    """
    @staticmethod
    def identity(x):
        return x

    @staticmethod
    def sigmoid(x):
        return np.exp(x) / (1 + np.exp(x))

    @staticmethod
    def tanh(x):
        return np.tanh(x)

    @staticmethod
    def relu(x):
        return np.maximum(0, x)

    @staticmethod
    def softmax(x):
        # Avoid numerical instability by subtracting the maximum value
        exp_values = np.exp(x - np.max(x, axis=0, keepdims=True))
        return exp_values / np.sum(exp_values, axis=0, keepdims=True)

    @staticmethod
    def grad_identity(x):
        return np.ones_like(x)  # Gradient of identity function is always 1

    @staticmethod
    def grad_sigmoid(x):
        sig = 1 / (1 + np.exp(-x))
        return sig * (1 - sig)  # Gradient of sigmoid function

    @staticmethod
    def grad_tanh(x):
        th = np.tanh(x)
        return 1 - th**2  # Gradient of tanh function

    @staticmethod
    def grad_relu(x):
        return np.where(x > 0, 1, 0)
    
    @staticmethod
    def grad_softmax(x):
        exp_values = np.exp(x - np.max(x, axis=0, keepdims=True))
        smax = exp_values / np.sum(exp_values, axis=0, keepdims=True)
        return smax * (1 - smax)
    

    def activate(input_matrix, activation_function):

        """This function computes activations"""

        if activation_function == "identity":
            return activations.identity(input_matrix)
        elif activation_function == "sigmoid":
            return activations.sigmoid(input_matrix)
        elif activation_function == "tanh":
            return activations.tanh(input_matrix)
        elif activation_function == "ReLU":
            return activations.relu(input_matrix)
        elif activation_function == "softmax":
            return activations.softmax(input_matrix)
        else:
            raise ValueError("Invalid activation function")
        
    def grad_activate(input_matrix, activation_function):

        """This function computes gradient of activations"""
        if activation_function == "identity":
            return activations.grad_identity(input_matrix)
        elif activation_function == "sigmoid":
            return activations.grad_sigmoid(input_matrix)
        elif activation_function == "tanh":
            return activations.grad_tanh(input_matrix)
        elif activation_function == "ReLU":
            return activations.grad_relu(input_matrix)
        elif activation_function == "softmax":
            return activations.grad_softmax(input_matrix)
        else:
            raise ValueError("Invalid activation function")

