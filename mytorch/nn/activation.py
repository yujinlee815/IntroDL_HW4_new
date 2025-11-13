import numpy as np


class Softmax:
    """
    A generic Softmax activation function that can be used for any dimension.
    """
    def __init__(self, dim=-1):
        """
        :param dim: Dimension along which to compute softmax (default: -1, last dimension)
        DO NOT MODIFY
        """
        self.dim = dim

    def forward(self, Z):
        """
        :param Z: Data Z (*) to apply activation function to input Z.
        :return: Output returns the computed output A (*).
        """
        if self.dim > len(Z.shape) or self.dim < -len(Z.shape):
            raise ValueError("Dimension to apply softmax to is greater than the number of dimensions in Z")
        
        # TODO: Implement forward pass
        # Compute the softmax in a numerically stable way
        # Apply it to the dimension specified by the `dim` parameter
        # Normalize dimension index to handle negative indices
        normalized_dim = self.dim if self.dim >= 0 else len(Z.shape) + self.dim
        # Subtract maximum for numerical stability (prevents overflow)
        max_vals = np.max(Z, axis=normalized_dim, keepdims=True)
        shifted_input = Z - max_vals
        # Compute exponentials
        exp_vals = np.exp(shifted_input)
        # Normalize by sum of exponentials
        sum_exp = np.sum(exp_vals, axis=normalized_dim, keepdims=True)
        self.A = exp_vals / sum_exp
        # Store normalized dimension for backward pass
        self.axis = normalized_dim
        
        return self.A

    def backward(self, dLdA):
        """
        :param dLdA: Gradient of loss wrt output
        :return: Gradient of loss with respect to activation input
        """
        # TODO: Implement backward pass
        
        # Get the shape of the input
        shape = self.A.shape
        # Find the dimension along which softmax was applied
        C = shape[self.axis]
           
        # Reshape input to 2D by moving the softmax dimension to the last position
        # Move the axis to the end for easier computation
        A_reshaped = np.moveaxis(self.A, self.axis, -1)
        dLdA_reshaped = np.moveaxis(dLdA, self.axis, -1)
        # Flatten all dimensions except the softmax dimension
        A_2d = A_reshaped.reshape(-1, C)
        dLdA_2d = dLdA_reshaped.reshape(-1, C)
        
        # Compute Jacobian-vector product for softmax: J * dLdA
        # The softmax Jacobian is: diag(s) - s * s^T, where s is softmax output
        # For vectorized computation: s * (dLdA - sum(s * dLdA))
        dot_product = np.sum(dLdA_2d * A_2d, axis=1, keepdims=True)
        dLdZ_2d = A_2d * (dLdA_2d - dot_product)

        # Reshape back to original dimensions if necessary
        # Restore the moved axis back to its original position
        dLdZ_reshaped = dLdZ_2d.reshape(A_reshaped.shape)
        dLdZ = np.moveaxis(dLdZ_reshaped, -1, self.axis)

        return dLdZ
 

    