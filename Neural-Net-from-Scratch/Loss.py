import numpy as np

from Activations import activations

class loss():

    def compute_loss(predictions, labels, loss_function, batch_size, weight_decay, fashionnet):

        if loss_function == "cross_entropy":

            losses = -1 * np.sum(np.multiply(labels, np.log(predictions))) / batch_size

        elif loss_function == "mean_squared_error":

            losses = (1/2) * np.sum((predictions - labels)**2) / batch_size

        else:

            raise ValueError("Invalid Loss Function")
        
        #Adding the regularization term to the loss functions

        #norm = 0

        #for i in range(1, fashionnet.total_layers):

        #    norm += np.power(fashionnet.parameters["W" + str(i)], 2)

        #losses = losses + (weight_decay/(2*batch_size)) * norm

        return losses


        
    def compute_grad_loss(predictions, label_train, loss_function, a):

        #Computes the gradient of the loss functions 
        
        if loss_function == "cross_entropy":

            gradout = -(label_train - predictions)

        elif loss_function == "mean_squared_error":
            
            gradout = np.multiply(2 *(predictions - label_train), activations.grad_activate(a, "softmax"))
        
        return gradout


    def calculate_accuracy(predictions, actual_labels):
     
        predicted_labels = np.argmax(predictions, axis=0)
        
        correct_predictions = np.sum(predicted_labels == actual_labels)
        
        total_samples = len(actual_labels)
        
        accuracy = correct_predictions / total_samples * 100
        
        return accuracy
