import numpy as np

class Linear:
    def __init__(self, in_features, out_features):
        """
        Initialize the weights and biases with zeros
        W shape: (out_features, in_features)
        b shape: (out_features,)  # Changed from (out_features, 1) to match PyTorch
        """
        # DO NOT MODIFY
        self.W = np.zeros((out_features, in_features))
        self.b = np.zeros(out_features)


    def init_weights(self, W, b):
        """
        Initialize the weights and biases with the given values.
        """
        # DO NOT MODIFY
        self.W = W
        self.b = b

    def forward(self, A):
        """
        :param A: Input to the linear layer with shape (*, in_features)
        :return: Output Z with shape (*, out_features)
        
        Handles arbitrary batch dimensions like PyTorch
        """
        # TODO: Implement forward pass
        # Compute linear transformation: Z = A * W^T + b
        # Use matrix multiplication with weight transpose for proper dimensions
        Z = np.matmul(A, self.W.T) + self.b
        
        # Store input for backward pass
        self.A = A
        
        return Z

    def backward(self, dLdZ):
        """
        :param dLdZ: Gradient of loss wrt output Z (*, out_features)
        :return: Gradient of loss wrt input A (*, in_features)
        """
        # TODO: Implement backward pass

        # Compute gradients (refer to the equations in the writeup)
        # Gradient with respect to input: dLdA = dLdZ * W
        dLdA = np.matmul(dLdZ, self.W)
        
        # Flatten batch dimensions for weight and bias gradient computation
        # Reshape to (batch_size, in_features) and (batch_size, out_features)
        batch_size = np.prod(self.A.shape[:-1])
        A_2d = self.A.reshape(batch_size, self.A.shape[-1])
        dLdZ_2d = dLdZ.reshape(batch_size, dLdZ.shape[-1])
        
        # Gradient with respect to weights: dLdW = dLdZ^T * A
        dLdW = np.matmul(dLdZ_2d.T, A_2d)
        
        # Gradient with respect to bias: dLdb = sum of dLdZ over batch dimension
        dLdb = np.sum(dLdZ_2d, axis=0)
        
        # Store gradients as instance variables
        self.dLdA = dLdA
        self.dLdW = dLdW
        self.dLdb = dLdb
        
        # Return gradient of loss wrt input
        return dLdA
