
import torch
import torch.nn as nn
import re
from typing import List, Tuple
from torch.nn import functional as F

def early_exit_criterion_entropy(y_hat, threshold):
    # Calculate the entropy of the output
    softmax_p = F.softmax(y_hat, dim=1)
    entropy = -torch.sum(softmax_p * torch.log(softmax_p), dim=1)
    
    return entropy <= threshold

def early_exit_criterion_inv_max_probability(y_hat, threshold):
    # Calculate the maximum softmax probability
    softmax_p = F.softmax(y_hat, dim=1)
    max_prob, _ = torch.max(softmax_p, dim=1)
    inv_max_prob = 1 - max_prob

    return inv_max_prob <= threshold

class TurnpikeNetwork(nn.Module):
    """
    Base class for turnpike-compatible neural network backbones.
    
    This class defines the common interface and provides shared implementations for
    models that support early exits, trajectory-based forward passes, and parameter
    manipulation. It's designed to work seamlessly with the Learner class and can
    be inherited by PreActResNet architectures.
    
    Subclasses must implement:
    - forward(x): Standard forward pass
    - forward_trajectory(x): Forward pass returning outputs after each block
    
    Common attributes:
    - num_classes: Number of output classes
    - num_blocks: Number of residual blocks (typically a list)
    - early_exits: ModuleList of early exit heads
    - early_exits_shared_parameters: Whether early exits share parameters
    - input_layers: Initial input processing layers
    - residual_blocks: Main computational blocks
    - output_layers: Final classification head
    - frozen_backbone: Whether backbone is frozen
    
    Example:
        >>> class MyCustomModel(TurnpikeNetwork):
        ...     def __init__(self, num_classes=10):
        ...         super().__init__()
        ...         self.num_classes = num_classes
        ...         # ... rest of initialization
        ...     
        ...     def forward(self, x):
        ...         return self.output_layers(self.residual_blocks(self.input_layers(x)))
        ...     
        ...     def forward_trajectory(self, x):
        ...         x = self.input_layers(x)
        ...         trajectory = []
        ...         for block in self.residual_blocks:
        ...             x = block(x)
        ...             trajectory.append(self.output_layers(x))
        ...         return trajectory
    """
    
    def __init__(self):
        super().__init__()
        self.num_classes: int = None
        self.num_blocks: list = None
        self.early_exits: nn.ModuleList = nn.ModuleList()
        self.early_exits_shared_parameters: bool = True
        self.input_layers: nn.Module = None
        self.residual_blocks: nn.Module = None
        self.output_layers: nn.Module = None
        self.frozen_backbone: bool = False
        self.every_x_exits = 1
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Standard forward pass through the model.
        
        Must be implemented by subclasses.
        
        Args:
            x: Input tensor
            
        Returns:
            Classification logits
        """
        raise NotImplementedError("Subclasses must implement forward()")
    
    def forward_trajectory(self, x: torch.Tensor, return_states: bool = False) -> List[torch.Tensor]:
        """
        Forward pass that returns outputs after each block (early exit trajectory).
        
        Must be implemented by subclasses to return a list of logit tensors at each
        early exit point, including the final output.
        
        Args:
            x: Input tensor
            return_states: If True, also return intermediate states before the output layers, else only the logits.
            
        Returns:
            List of logit tensors (torch.Tensor) at each early exit point, including final output
        """
        raise NotImplementedError("Subclasses must implement forward_trajectory()")

    def forward_early_exits(self, x, threshold, criterion="standard", output_indices=None):
        """
        Greedy early-exit forward pass using a thresholding criterion.

        Returns a tuple (y, used_count) where `y` is the logits from the exit
        classifier that triggered the early exit (or final output), and
        `used_count` is the number of residual blocks processed (1-based).

        Args:
            x: input tensor
            threshold: single value or list of thresholds (one per exit)
            criterion: "standard" for entropy-based, "max_softmax" for 1-max_prob
            output_indices: optional list of block indices to consider
        """

        x = self.input_layers(x)

        if not isinstance(threshold, (list, tuple)):
            threshold = [threshold] * (len(self.residual_blocks) + 1)

        if output_indices is None:
            output_indices = list(range(len(self.residual_blocks)))

        criteria_dict = {
            "standard": early_exit_criterion_entropy,
            "max_softmax": early_exit_criterion_inv_max_probability,
        }
        early_exit_criterion = criteria_dict.get(criterion, None)
        if early_exit_criterion is None:
            raise ValueError(f"Unsupported early exit method: {criterion}")

        last_idx = -1
        threshold_idx = 0
        for i, idx in enumerate(output_indices):
            # run only the new part of the residual blocks
            x = self.residual_blocks[last_idx + 1: idx](x)

            if idx != len(self.residual_blocks) and self._has_exit(idx - 1):
                y = self.early_exits[idx](x)
                if early_exit_criterion(y, threshold[threshold_idx]):
                    return y, i + 1
                threshold_idx += 1
            last_idx = idx - 1

        x = self.residual_blocks[last_idx + 1:](x)
        y = self.output_layers(x)
        return y, len(output_indices) + 1
    
    @property
    def device(self) -> torch.device:
        """Get the device of the model."""
        return next(self.parameters()).device
    
    def get_backbone_named_parameters(self) -> List[Tuple[str, torch.nn.Parameter]]:
        """
        Get all backbone parameters (input, residual blocks, and output layers).
        
        Returns:
            List of (name: str, parameter: torch.nn.Parameter) tuples for all backbone components
        """
        params = []
        if self.input_layers is not None:
            params.extend(self.input_layers.named_parameters())
        if self.residual_blocks is not None:
            params.extend(self.residual_blocks.named_parameters())
        if self.output_layers is not None:
            params.extend(self.output_layers.named_parameters())
        return params
    
    def get_residual_blocks_named_parameters(self) -> List[Tuple[str, torch.nn.Parameter]]:
        """Get parameters from residual blocks only.
        
        Returns:
            List of (name: str, parameter: torch.nn.Parameter) tuples from residual blocks
        """
        if self.residual_blocks is None:
            return []
        return list(self.residual_blocks.named_parameters())
    
    def get_input_layers_named_parameters(self) -> List[Tuple[str, torch.nn.Parameter]]:
        """Get parameters from input layers only.
        
        Returns:
            List of (name: str, parameter: torch.nn.Parameter) tuples from input layers
        """
        if self.input_layers is None:
            return []
        return list(self.input_layers.named_parameters())
    
    def get_output_layers_named_parameters(self) -> List[Tuple[str, torch.nn.Parameter]]:
        """Get parameters from output layers only.
        
        Returns:
            List of (name: str, parameter: torch.nn.Parameter) tuples from output layers
        """
        if self.output_layers is None:
            return []
        return list(self.output_layers.named_parameters())
    
    def get_early_exit_named_parameters(self) -> List[Tuple[str, torch.nn.Parameter]]:
        """
        Get parameters from early exit heads (excluding shared final exit).
        
        Returns:
            List of (name, parameter) tuples for early exit-specific parameters.
            Returns empty list if early exits share parameters with output layers.
        """
        if self.early_exits_shared_parameters or len(self.early_exits) == 0:
            return []
        # Exclude the last exit which typically shares parameters with output_layers
        return [(name, param)
                for module in self.early_exits[:-1]
                for name, param in module.named_parameters()
                if not getattr(module, 'mock', False)]
    
    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters (input, residual blocks, output layers)."""
        self.frozen_backbone = True
        for _, param in self.get_backbone_named_parameters():
            param.requires_grad = False
    
    def calculate_parameter_norms(self, 
                                 normalize_by_num_parameters: bool = False,
                                 parameter_type: str = "") -> List[float]:
        """
        Calculate per-block sum of squared parameter norms.
        
        Args:
            normalize_by_num_parameters: If True, normalize by number of parameters
            parameter_type: Regex pattern to filter parameters (e.g., "weight" to match only weights)
            
        Returns:
            List of float values representing parameter norms, one per residual block in residual_blocks
        """
        if self.residual_blocks is None:
            return []
        
        norms = []
        for _, block in self.residual_blocks.named_children():
            params = [p.norm() ** 2 for n, p in block.named_parameters() 
                     if re.search(parameter_type, n)]
            if params:
                total = torch.sum(torch.stack(params))
            else:
                total = torch.tensor(0.0)
            
            if normalize_by_num_parameters:
                numel = sum(p.numel() for n, p in block.named_parameters() 
                           if re.search(parameter_type, n))
                norms.append(total.item() / numel if numel > 0 else total.item())
            else:
                norms.append(total.item())
        return norms
    
    def get_parameter_groups(self, 
                             lr: float, 
                             weight_decay: float, 
                             stage_cost_weight: float,
                             normalize_weight_decay: bool = True, 
                             normalize_learning_rate: bool = True, 
                             weight_decay_output_layers: bool=True) -> List[dict]:
        """
        Args:
            lr: Default learning rate.
            weight_decay: Default weight decay.
            stage_cost_weight: Weight for EE loss function.
            normalize_weight_decay: Whether to normalize the weight decay of the early exits.
            normalize_learning_rate: Whether to normalize the learning rate of the early exits.
            weight_decay_output_layers: Whether to apply weight decay to output layers.

        If the networks are trained with the stage cost, the corresponding parameters should have their learning rate also weighted by the stage cost weight.
        In addition, some parameters (e.g., biases and batch norm parameters) should not be decayed, and some parameters (e.g., early exit heads) should have a different learning rate.
        This function builds these parameter groups for the optimizer.
        In this default implementations, we let the optimizer set the lr and weight decay to its default values for all parameters.
        """

        return [
            {
            "params": [param for _, param in self.named_parameters()]
            }
        ]