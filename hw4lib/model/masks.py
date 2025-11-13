import torch

''' 
TODO: Implement this function.

Specification:
- Function should create a padding mask that identifies padded positions in the input
- Mask should be a boolean tensor of shape (N, T) where:
  * N = batch size from padded_input
  * T = sequence length from padded_input
- True values indicate padding positions that should be masked
- False values indicate valid positions that should not be masked
- Padding is assumed to be on the right side of sequences
- Each sequence in the batch may have different valid lengths
- Mask should be on same device as input tensor
'''
def PadMask(padded_input, input_lengths):
    """ 
    Create a mask to identify non-padding positions. 
    Args:
        padded_input: The input tensor with padding, shape (N, T, ...) or (N, T).
        input_lengths: The actual lengths of each sequence before padding, shape (N,).
    Returns:
        A boolean mask tensor with shape (N, T), where: 
            - padding positions are marked with True 
            - non-padding positions are marked with False.
    """
    # TODO: Implement PadMask
    # Extract dimensions and device information
    batch_size, seq_len = padded_input.shape[0], padded_input.shape[1]
    device = padded_input.device
    
    # Create position indices for each sequence position
    position_indices = torch.arange(seq_len, device=device).unsqueeze(0).repeat(batch_size, 1)
    # Expand input_lengths to match position_indices shape for comparison
    length_tensor = input_lengths.to(device).unsqueeze(1).expand(batch_size, seq_len)
    # Create mask: True where position >= actual length (i.e., padding positions)
    padding_mask = position_indices >= length_tensor
    
    return padding_mask

''' 
TODO: Implement this function.

Specification:
- Function should create a causal mask for self-attention
- Mask should be a boolean tensor of shape (T, T) where T is sequence length
- True values indicate positions that should not attend to each other
- False values indicate positions that can attend to each other
- Causal means each position can only attend to itself and previous positions
- Mask should be on same device as input tensor
- Mask should be upper triangular (excluding diagonal)
'''
def CausalMask(padded_input):
    """ 
    Create a mask to identify non-causal positions. 
    Args:
        padded_input: The input tensor with padding, shape (N, T, ...) or (N, T).
    
    Returns:
        A boolean mask tensor with shape (T, T), where: 
            - non-causal positions (don't attend to) are marked with True 
            - causal positions (can attend to) are marked with False.
    """
    # TODO: Implement CausalMask
    # Get sequence length and device from input
    seq_len = padded_input.shape[1]
    device = padded_input.device
    
    # Create row and column indices for the attention matrix
    row_indices = torch.arange(seq_len, device=device).unsqueeze(1)
    col_indices = torch.arange(seq_len, device=device).unsqueeze(0)
    # Causal mask: True where column > row (positions that should not attend)
    # This creates an upper triangular mask excluding the diagonal
    causal_mask = col_indices > row_indices
    
    return causal_mask

