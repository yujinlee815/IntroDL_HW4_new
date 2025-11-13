import numpy as np
from .activation import Softmax

class ScaledDotProductAttention:
    """
    Scaled Dot Product Attention
    """ 
    def __init__(self):
        '''
        Initialize the ScaledDotProductAttention class.
        '''
        # Initialize your softmax layer
        # What dimension should you pass to the softmax constructor?
        # Softmax should be applied along the last dimension (source sequence dimension)
        self.eps = 1e10 # DO NOT MODIFY
        self.softmax = Softmax(dim=-1)
        
    
    def forward(self, Q, K, V, mask=None):
        """
        :param Q: Query matrix of shape (N, ..., H, L, E) where L is target sequence length
        :param K: Key matrix of shape (N, ..., H, S, E) where S is source sequence length
        :param V: Value matrix of shape (N, ..., H, S, Ev) where Ev is value dimension
        :param mask: Boolean mask matrix of shape (N, ..., H, L, S) or broadcastable shape where 1/True indicates a position to ignore
        :return: Output matrix of shape (N, ..., H, L, Ev)
        """
        # TODO: Implement forward pass
        
        # Store inputs for backward pass
        self.Q = Q
        self.K = K
        self.V = V
        self.mask = mask
        # Store key dimension for scaling
        self.d_k = Q.shape[-1]
        
        # Calculate attention scores: (N, ..., H, L, S)
        # (N, ..., H, L, E) @ (N, ..., H, E, S) -> (N, ..., H, L, S)
        # Transpose K to get (N, ..., H, E, S) from (N, ..., H, S, E)
        K_transposed = np.transpose(K, axes=(*range(len(K.shape)-2), -1, -2))
        # Compute raw dot product scores
        raw_scores = np.matmul(Q, K_transposed)
        # Scale by sqrt of key dimension for numerical stability
        scaled_dot_product = raw_scores / np.sqrt(self.d_k)
        
        # Apply mask before softmax if provided
        # If mask is not None, add -self.eps to the attention scores for positions to ignore
        if mask is not None:
            # Convert mask to float and multiply by eps, then subtract from scores
            mask_float = mask.astype(np.float32)
            scaled_dot_product = scaled_dot_product - self.eps * mask_float

        # Compute attention scores: Apply softmax along S dimension (N, ..., H, L, S)
        self.attention_scores = self.softmax.forward(scaled_dot_product)

        # Calculate output: (N, ..., H, L, Ev)
        # (N, ..., H, L, S) @ (N, ..., H, S, Ev) -> (N, ..., H, L, Ev) 
        output = np.matmul(self.attention_scores, V)
        # Store output for backward pass
        self.output = output

        # Return output
        return output
    
    def backward(self, d_output):
        """
        :param d_output: Gradient of loss wrt output of shape (N, ..., H, L, Ev)
        :return: Gradient of loss wrt input Q, K, V
        """
        # TODO: Implement backward pass

        # Calculate gradients for V: (N, ..., H, S, Ev)
        # (N, ..., H, L, S) @ (N, ..., H, S, Ev) -> (N, ..., H, L, Ev) 
        # Use the transpose of stored softmax output to swap last two dimensions   
        # Transpose attention_scores: (N, ..., H, L, S) -> (N, ..., H, S, L)
        attn_scores_T = np.transpose(self.attention_scores, axes=(*range(len(self.attention_scores.shape)-2), -1, -2))
        d_V = np.matmul(attn_scores_T, d_output)
        
        # Calculate gradients for attention scores
        # (N, ..., H, L, Ev) @ (N, ..., H, Ev, S) -> (N, ..., H, L, S)
        # Transpose V: (N, ..., H, S, Ev) -> (N, ..., H, Ev, S)
        V_transposed = np.transpose(self.V, axes=(*range(len(self.V.shape)-2), -1, -2))
        d_attention_scores = np.matmul(d_output, V_transposed)
        # Backpropagate through softmax
        d_scaled_dot_product = self.softmax.backward(d_attention_scores)
        
        # Scale gradients by sqrt(d_k)
        # The scaling factor was applied in forward, so we need to divide by it in backward
        d_scaled_raw = d_scaled_dot_product / np.sqrt(self.d_k)
        
        # Calculate gradients for Q and K
        # (N, ..., H, L, S) @ (N, ..., H, S, E) -> (N, ..., H, L, E)   
        d_Q = np.matmul(d_scaled_raw, self.K)
        # (N, ..., H, L, S) @ (N, ..., H, L, E) -> (N, ..., H, S, E)
        # Transpose d_scaled_raw: (N, ..., H, L, S) -> (N, ..., H, S, L)
        d_scaled_raw_T = np.transpose(d_scaled_raw, axes=(*range(len(d_scaled_raw.shape)-2), -1, -2))
        d_K = np.matmul(d_scaled_raw_T, self.Q)
        
        # Return gradients for Q, K, V
        return d_Q, d_K, d_V

