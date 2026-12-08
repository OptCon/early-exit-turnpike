'''Pre-activation ResNet in PyTorch.

Reference:
[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    Identity Mappings in Deep Residual Networks. arXiv:1603.05027
'''

# https://github.com/kuangliu/pytorch-cifar/blob/master/models/preact_resnet.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import itertools
from collections import OrderedDict
import copy
import re
from typing import List, Optional, Sequence, Tuple, Union
from typing_extensions import override

from turnpike_network import TurnpikeNetwork, early_exit_criterion_entropy, early_exit_criterion_inv_max_probability


def get_norm_layer(norm, num_features):
    """Returns the normalization layer based on the norm parameter."""
    if norm == 'batchnorm':
        return nn.BatchNorm2d(num_features)
    elif norm == 'identity':
        return nn.Identity()
    elif norm == 'layernorm':
        return nn.GroupNorm(1, num_features)  # LayerNorm for 2D
    elif norm == 'groupnorm':
        return nn.GroupNorm(32, num_features)  # GroupNorm with 32 groups
    else:
        raise ValueError(f"Unsupported normalization type: {norm}")

def fuse_two_conv_weights(W1, W2):
    """
    Fuse two convolutional weight tensors W1 and W2.

    W1: [C_mid, C_in, K1, K1]
    W2: [C_out, C_mid, K2, K2]
    Returns: [C_out, C_in, K1 + K2 - 1, K1 + K2 - 1]
    """
    print("W1 shape:", W1.shape)
    print("W2 shape:", W2.shape)
    padding = W2.shape[-1] - 1
    # Flip because this is actually correlation, and permute to adapt to BHCW
    k3 = torch.conv2d(W1.permute(1, 0, 2, 3), W2.flip(-1, -2),
                      padding=padding).permute(1, 0, 2, 3)
    return k3

def merge_conv_layers(conv_layers):
    """
    Merge a list of Conv2d layers into a single Conv2d layer, accounting for strides.
    
    Args:
        conv_layers (list of nn.Conv2d): List of convolution layers to merge.
    
    Returns:
        nn.Conv2d: A single convolutional layer with the fused weight and stride.
    """
    if len(conv_layers) == 0:
        return None
    elif len(conv_layers) == 1:
        return conv_layers[0]

    # Start with the weight of the first layer
    current_weight = conv_layers[0].weight.data.clone()

    # Iterate over all subsequent layers and fuse them
    for i in range(1, len(conv_layers)):
        current_weight = fuse_two_conv_weights(current_weight, conv_layers[i].weight.data)

    # Calculate the final stride by multiplying all strides together
    final_stride = 1
    for layer in conv_layers:
        final_stride *= layer.stride[0]  # Assuming square strides

    # Create the final Conv2d layer with the fused weight and stride
    final_layer = nn.Conv2d(
        in_channels=conv_layers[0].in_channels,
        out_channels=conv_layers[-1].out_channels,
        kernel_size=current_weight.shape[-1],
        stride=final_stride,
        bias=False
    )
    print("Final layer kernel size:", current_weight.shape)

    # Copy the fused weights into the final layer
    final_layer.weight.data.copy_(current_weight)

    return final_layer

class PreActBlock(nn.Module):
    '''Pre-activation version of the BasicBlock.'''
    expansion = 1

    def __init__(self, in_planes, out_planes, stride=1, norms="batchnorm", preact_shortcut=True, plain_net=False):
        super(PreActBlock, self).__init__()
        if isinstance(norms, str):
            norms = [norms, norms] 
        self.norms = norms
        self.preact_shortcut = preact_shortcut
        self.plain_net = plain_net


        self.add_module('bn1', get_norm_layer(norms[0], in_planes))
        self.add_module('conv1', nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False))

        self.add_module('bn2', get_norm_layer(norms[1], out_planes))
        self.add_module('conv2', nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False))

        if in_planes != out_planes:
            self.add_module('shortcut', nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*out_planes, kernel_size=1, stride=stride, bias=False)
            ))

        self.relu = nn.ReLU(inplace=False)  # ReLU activation


        self._initialize_weights()
        
    def forward(self, x):
        out = self.relu(self.bn1(x))
        if self.preact_shortcut:
            shortcut = self.shortcut(out) if hasattr(self, 'shortcut') else x
        else:
            shortcut = self.shortcut(x) if hasattr(self, 'shortcut') else x
        out = self.conv1(out)
        out = self.conv2(self.relu(self.bn2(out)))
        if not self.plain_net:
            out += shortcut
        return out

    def _initialize_weights(self):
        # Kaiming Normal Initialization for conv layers
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_out', nonlinearity='relu')
        
        # Initialize the shortcut layer if it exists
        if hasattr(self, 'shortcut') and isinstance(self.shortcut, nn.Sequential):
            for layer in self.shortcut:
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu') # identity
        
        # Dynamically initialize batch normalization layers
        for name, module in self.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)  # gamma = 1
                nn.init.constant_(module.bias, 0)    # beta = 0
        
        # Bias initialization (set biases to 0)
        if self.conv1.bias is not None:
            nn.init.constant_(self.conv1.bias, 0)
        if self.conv2.bias is not None:
            nn.init.constant_(self.conv2.bias, 0)
        
        if hasattr(self, 'shortcut') and isinstance(self.shortcut[0], nn.Conv2d):
            for layer in self.shortcut:
                if isinstance(layer, nn.Conv2d) and layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

class PreActBottleneck(nn.Module):
    '''Pre-activation version of the original Bottleneck module.'''
    expansion = 4

    def __init__(self, in_planes, out_planes, stride=1, norms="batchnorm", preact_shortcut=True, plain_net=False):
        super(PreActBottleneck, self).__init__()
        if isinstance(norms, str):
            norms = [norms, norms, norms]
        self.norms = norms
        self.preact_shortcut = preact_shortcut
        self.plain_net = plain_net

        bottleneck_planes = out_planes // PreActBottleneck.expansion
        self.add_module('bn1', get_norm_layer(norms[0], in_planes))
        self.add_module('conv1', nn.Conv2d(in_planes, bottleneck_planes, kernel_size=1, bias=False))
        self.add_module('bn2', get_norm_layer(norms[1], bottleneck_planes))
        self.add_module('conv2', nn.Conv2d(bottleneck_planes, bottleneck_planes, kernel_size=3, stride=stride, padding=1, bias=False))
        self.add_module('bn3', get_norm_layer(norms[2], bottleneck_planes))
        self.add_module('conv3', nn.Conv2d(bottleneck_planes, out_planes, kernel_size=1, bias=False))

        if in_planes != out_planes:
            self.add_module('shortcut', nn.Sequential(
                nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)
            ))

        self.relu = nn.ReLU(inplace=False)  # ReLU activation

        self._initialize_weights()

    def forward(self, x):
        out = self.relu(self.bn1(x))
        if self.preact_shortcut:
            shortcut = self.shortcut(out) if hasattr(self, 'shortcut') else x
        else:
            shortcut = self.shortcut(x) if hasattr(self, 'shortcut') else x
        out = self.conv1(out)
        out = self.conv2(self.relu(self.bn2(out)))
        out = self.conv3(self.relu(self.bn3(out)))
        if not self.plain_net:
            out += shortcut
        return out

    def _initialize_weights(self):
        # Kaiming Normal Initialization for conv layers
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv3.weight, mode='fan_out', nonlinearity='relu')
        
        # Initialize the shortcut layer if it exists
        if hasattr(self, 'shortcut') and isinstance(self.shortcut, nn.Sequential):
            for layer in self.shortcut:
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu') # identity
        
        # Batch Normalization initialization
        for name, module in self.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)  # gamma = 1
                nn.init.constant_(module.bias, 0)    # beta = 0

        # Bias initialization (set biases to 0)
        if self.conv1.bias is not None:
            nn.init.constant_(self.conv1.bias, 0)
        if self.conv2.bias is not None:
            nn.init.constant_(self.conv2.bias, 0)
        if self.conv3.bias is not None: 
            nn.init.constant_(self.conv3.bias, 0)
        
        if hasattr(self, 'shortcut') and isinstance(self.shortcut[0], nn.Conv2d):
            for layer in self.shortcut:
                if isinstance(layer, nn.Conv2d) and layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

class PreActResNet(TurnpikeNetwork):
    # Pre-activation ResNet [1], original code: https://github.com/KaimingHe/resnet-1k-layers/blob/master/resnet-pre-act.lua
    def __init__(self, block, 
                 num_blocks, 
                 conv1_size=7,
                 conv1_stride = None, 
                 pooling_after_conv1=True,
                 conv1_num_filters=64, 
                 num_classes=10, 
                 num_color_chanels=3, 
                 early_exits_shared_parameters=True, 
                 combine_early_exits_conv_layers=False,
                 early_exit_separate_bn_statistics=True,
                 subnet_depth=None, 
                 remove_blocks=None,
                 relu_in=True, 
                 relu_out=True, 
                 initialization_checkpoint=None,
                 subnetwork_checkpoint=None,
                 norms="batchnorm",
                 preact_shortcut=True,
                 rb_in_shortcut=False,
                 every_x_exits=1,
                 plain_net=False):
        
        super(PreActResNet, self).__init__()
        self.num_color_chanels = num_color_chanels
        self.num_classes = num_classes
        self.conv1_num_filters = conv1_num_filters
        self.num_blocks = num_blocks    
        self.early_exits_shared_parameters = early_exits_shared_parameters
        self.combine_early_exits_conv_layers = combine_early_exits_conv_layers
        self.early_exit_separate_bn_statistics = early_exit_separate_bn_statistics
        self.norms = norms  # Store the norm parameter
        self.preact_shortcut = preact_shortcut
        self.frozen_backbone = False
        self.rb_in_shortcut = rb_in_shortcut
        self.every_x_exits = every_x_exits
        self.plain_net = plain_net


        # input layer batch norm and max pooling
        self.input_layers = nn.Sequential()
        if conv1_stride is None:
             conv1_stride = 3 if conv1_size == 7 else 1
        self.input_layers.add_module('conv1', nn.Conv2d(self.num_color_chanels, self.conv1_num_filters, kernel_size=conv1_size, stride=conv1_stride, padding=3 if conv1_size == 7 else 1, bias=False))
        # https://github.com/weiaicunzai/pytorch-cifar100/blob/master/models/preactresnet.py with these layers
        # For the first Residual Unit (that follows a stand-alone convolutional layer, conv1), we adopt the first activation right after conv1 and before splitting into
        # two paths; for the last Residual Unit (followed by average pooling and a fullyconnected classifier), we adopt an extra activation right after its element-wise
        # addition.
        if relu_in:
            self.input_layers.add_module('bn1', nn.BatchNorm2d(self.conv1_num_filters))
            self.input_layers.add_module('relu1', nn.ReLU(inplace=False))  # ReLU activation
        if pooling_after_conv1:
            self.input_layers.add_module('maxpool_after_conv1', nn.MaxPool2d(kernel_size=3, stride=2, padding=1))


        if block == PreActBottleneck:
            # bottleneck block
            # local nStages = {16, 64, 128, 256}
            # https://github.com/KaimingHe/resnet-1k-layers/blob/master/resnet-pre-act.lua
            num_filters = [self.conv1_num_filters ] + [self.conv1_num_filters * 4 * (2 ** i) for i in range(len(num_blocks))]
        else:
            # basic block
            num_filters = [self.conv1_num_filters ] + [self.conv1_num_filters * (2 ** i) for i in range(len(num_blocks))]

        print(f"{num_filters=}")
        self.residual_blocks = nn.Sequential()

        rb_number = 0
        for i, num_blocks_i in enumerate(self.num_blocks):
            for j in range(num_blocks_i):
                if j == 0 and i == 0:
                    # no stride nor expansion in the very first block
                    stride = 1 
                elif j == 0:
                    # stride two and double the number of channels in the first block of every other stage
                    stride = 2 
                else:
                    stride = 1

                if j == 0:
                    in_planes = num_filters[i]
                    out_planes = num_filters[i+1]
                else:
                    in_planes = num_filters[i+1]
                    out_planes = num_filters[i+1]

                layer = block(in_planes, out_planes, stride=stride, norms=norms, preact_shortcut=preact_shortcut, plain_net=plain_net)
                self.residual_blocks.add_module(f'rb_{rb_number}', layer)
                
                rb_number += 1

                in_planes = out_planes

        assert not (hasattr(self.residual_blocks[0], 'shortcut') and self.preact_shortcut and relu_in), "The first residual block should not have a shortcut connection and should have a ReLU activation after the input layer."

        # The output layers
        self.output_layers = nn.Sequential()
        if relu_out:
            self.output_layers.add_module('bn_out', nn.BatchNorm2d(in_planes))
            self.output_layers.add_module('relu_out', nn.ReLU(inplace=False))
        self.output_layers.add_module('global_avg_pooling', nn.AdaptiveAvgPool2d((1, 1)))
        self.output_layers.add_module('flatten', nn.Flatten())
        self.output_layers.add_module('linear', nn.Linear(in_planes, num_classes))

        self._initialize_weights()

        self.allowed_exits = [i for i in range(-1,len(self.residual_blocks),self.every_x_exits)]    
        print(f"allowed exits {self.allowed_exits}")
        self._add_early_exits()

        if initialization_checkpoint is not None:
            self.load_initialization(initialization_checkpoint)

        if subnet_depth is not None:
            self.extract_subnetwork(subnet_depth)

        if subnetwork_checkpoint is not None:
            self.load_initialization(subnetwork_checkpoint)

        if remove_blocks is not None:
            self.remove_blocks(remove_blocks)

    def _has_exit(self, idx: int) -> bool:
        return (idx == -1) or (idx == len(self.residual_blocks)-1) or idx in self.allowed_exits        

    def _add_early_exits(self) -> None:
        self.early_exits = nn.ModuleList()

        class MockExit(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.mock = True

            def forward(self,x):
                raise NotImplementedError()


        for block_index in range(-1, len(self.residual_blocks)):
            # filter for allowed exits, first and last true
            if not self._has_exit(block_index):
                self.early_exits.append(MockExit())
                continue

            # Skip connections after the current block
            if self.combine_early_exits_conv_layers:
                skip_connections_after = OrderedDict()
                skip_connections_after_list = []
                for i in range(block_index + 1, len(self.residual_blocks)):
                    if hasattr(self.residual_blocks[i], 'shortcut'):
                        if len(self.residual_blocks[i].shortcut) == 1 and \
                            isinstance(self.residual_blocks[i].shortcut[0], nn.Conv2d):
                                skip_connections_after_list.append(self.residual_blocks[i].shortcut[0])
                if len(skip_connections_after_list) > 0:
                    skip_connection_after = merge_conv_layers(skip_connections_after_list)
                    skip_connections_after["skip"] = skip_connection_after
            else:
                skip_connections_after = []
                for i in range(block_index + 1, len(self.residual_blocks)):
                    if hasattr(self.residual_blocks[i], 'shortcut'):
                        if self.rb_in_shortcut:
                            # include the full residual block into the shortcut
                            skip_connections_after.append((f"skip_{i}_rb", self.residual_blocks[i]))
                        else:
                            # standard shortcut with the 1x1 convolutions
                            if self.preact_shortcut:
                                skip_connections_after.append((f"skip_{i}_bn1", self.residual_blocks[i].bn1))
                                skip_connections_after.append((f"skip_{i}_relu", self.residual_blocks[i].relu))
                            skip_connections_after.append((f"skip_{i}", self.residual_blocks[i].shortcut))
                skip_connections_after = OrderedDict(skip_connections_after)

            # Construct early exit module
            early_exit_dict = OrderedDict(
                itertools.chain(skip_connections_after.items(), self.output_layers.named_children())
            )

            # Deepcopy only if shared parameters are NOT used
            if block_index != (len(self.residual_blocks) -1): 
                if not self.early_exits_shared_parameters:
                    early_exit = nn.Sequential(early_exit_dict)       
                    early_exit = copy.deepcopy(early_exit)
                elif self.early_exit_separate_bn_statistics:
                    # Create a new BatchNorm2d layer with separate statistics for all but the last early exit
                    for name, module in early_exit_dict.items():
                        if isinstance(module, nn.BatchNorm2d):
                            early_exit_dict[name] = nn.BatchNorm2d(module.num_features) # own running statistics, shared weight and bias
                            early_exit_dict[name].weight = module.weight
                            early_exit_dict[name].bias = module.bias
                            early_exit_dict[name]._parameters["weight"] = module.weight
                            early_exit_dict[name]._parameters["bias"] = module.bias
                        early_exit = nn.Sequential(early_exit_dict)     
                else:
                    early_exit = nn.Sequential(early_exit_dict)
            else:
                # just use this one for the last early exit (= output of the backbone)
                early_exit = nn.Sequential(early_exit_dict)
            self.early_exits.append(early_exit)


    def extract_subnetwork(self, num_rbs: int) -> "PreActResNet":
        if num_rbs > len(self.residual_blocks):
            raise ValueError(f"num_rbs={num_rbs} exceeds total residual blocks={len(self.residual_blocks)}")
            
        self.early_exits = self.early_exits[:num_rbs+1] # throw away the early exits after the last residual block
        self.residual_blocks = self.residual_blocks[:num_rbs]

        # The output layer is now the output of the last residual block
        self.output_layers = self.early_exits[-1]

        new_num_blocks = []
        total_blocks = 0
        for i in range(len(self.num_blocks)):
            if self.num_blocks[i] + total_blocks <= num_rbs:
                new_num_blocks.append(self.num_blocks[i])
                total_blocks += self.num_blocks[i]
            else:
                blocks_to_copy = num_rbs - total_blocks
                new_num_blocks.append(blocks_to_copy)
                break
        self.num_blocks = new_num_blocks
        print(f"Extractes subresnet {new_num_blocks=}")

    def remove_blocks(self, blocks_to_remove: Sequence[int]) -> None:
        """
        Removes the specified residual blocks from the network.

        Args:
            blocks_to_remove (list[int]): Indices of the residual blocks to remove.
        """
        if not all(0 <= idx < len(self.residual_blocks) for idx in blocks_to_remove):
            raise ValueError(f"One or more indices in {blocks_to_remove} are out of range for total residual blocks={len(self.residual_blocks)}")

        # Sort the indices to remove in descending order to avoid index shifting during removal
        blocks_to_remove = sorted(blocks_to_remove, reverse=True)

        # First remove the latest layers, if any layers are part of the very last layers
        last_layer = len(self.residual_blocks)
        remaining_to_be_removed = blocks_to_remove.copy()
        for block_idx in blocks_to_remove:
            if block_idx == last_layer - 1:
                last_layer -= 1
                remaining_to_be_removed.remove(block_idx)
            else:
                break
        if last_layer < len(self.residual_blocks):
            print(f"First extract the subnetwork with {last_layer} residual blocks")
            self.extract_subnetwork(last_layer)


        print(f"Now removing the remaining blocks {remaining_to_be_removed=}")


        # Now sort in ascending order to remove the remaining blocks
        remaining_to_be_removed = sorted(remaining_to_be_removed)
        new_blocks = []
        for i, (name, layer) in enumerate(self.residual_blocks.named_children()):
            if i in remaining_to_be_removed:
                # Replace the residual block by  its shortcut
                if hasattr(layer, 'shortcut'):
                    new_blocks.append((name, layer.shortcut))
            else:
                new_blocks.append((name, layer))
        new_blocks = OrderedDict(new_blocks)
        
        # Assign back to self.residual_blocks
        self.residual_blocks = nn.Sequential(new_blocks)
        
        self.early_exits = nn.ModuleList(
            [layer for i, layer in enumerate(self.early_exits) if i == 0 or i - 1 not in remaining_to_be_removed]
        )

        # Update self.num_blocks to reflect the removal
        new_num_blocks = []
        current_block_index = 0
        for num in self.num_blocks:
            count = 0
            for _ in range(num):
                if current_block_index not in remaining_to_be_removed:
                    count += 1
                current_block_index += 1
            if count > 0:
                new_num_blocks.append(count)
        self.num_blocks = new_num_blocks



    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Overrides TurnpikeNetwork.forward.
        # input layers
        out = self.input_layers(x)

        # residual blocks
        out = self.residual_blocks(out)
        
        # output
        out = self.output_layers(out)
        return out
    
    @override
    def forward_trajectory(
        self,
        x: torch.Tensor,
        return_states: bool = False,
    ) -> Union[List[torch.Tensor], Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]]:
        # Overrides TurnpikeNetwork.forward_trajectory.
        # input layer
        x = self.input_layers(x)
        
        output_trajectory = []
        state_trajectory = []
        penultimate_trajectory = []

        early_exit_idx = 0
        for i in range(len(self.residual_blocks) + 1):
            # Update the state
            if i > 0:
                x = self.residual_blocks[i-1](x)
            if return_states:  
                state_trajectory.append(x)
            
            # Calculate the corresponding output by forwarding the state through all the following fowrward shortcuts
            if i == 0 or isinstance(self.residual_blocks[i-1], (PreActBlock, PreActBottleneck)):
                if return_states and self._has_exit(i-1):
                    penultimate_y = x
                    for layer in self.early_exits[early_exit_idx][:-1]:
                        penultimate_y = layer(penultimate_y)
                    penultimate_trajectory.append(penultimate_y)

                # only do this if the block is a residual block and not a leftover shortcut
                if self._has_exit(i-1):
                    y = self.early_exits[early_exit_idx](x)
                    output_trajectory.append(y)
                early_exit_idx += 1
                

        if return_states:
            return output_trajectory, state_trajectory, penultimate_trajectory
        else:
            return output_trajectory

    @override
    def forward_early_exits(
        self,
        x: torch.Tensor,
        threshold: Union[float, Sequence[float]],
        criterion: str = "standard",
        output_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, int]:
        # Overrides TurnpikeNetwork.forward_early_exits.
        """
        Early-exit forward pass: returns at the first exit in `output_indices` whose output meets the threshold criterion
        ("standard": entropy, "max_softmax": 1 - max softmax probability).
        """

        x = self.input_layers(x)

        # reshape the threshold to a list if needed
        if not isinstance(threshold, (list, tuple)):
            threshold = [threshold] * (len(self.residual_blocks) + 1)

        if output_indices is None:
            output_indices = list(range(len(self.residual_blocks)))

        # Find the correct criterion function
        criteria_dict = {
            "standard": early_exit_criterion_entropy,
            "max_softmax": early_exit_criterion_inv_max_probability
        }
        early_exit_criterion = criteria_dict.get(criterion, None)
        if early_exit_criterion is None:
            raise ValueError(f"Unsupported early exit method: {criterion}")

        last_idx = -1
        threshold_idx = 0
        for i, idx in enumerate(output_indices):
            # run only the *new* part of the residual blocks
            x = self.residual_blocks[last_idx + 1 : idx](x)


            if idx != len(self.residual_blocks) and self._has_exit(idx - 1):
                y = self.early_exits[idx](x) 
                # not the last residual blocks use early exiting
                if early_exit_criterion(y, threshold[threshold_idx]):
                    return y, i + 1  # return the output and the number of residual blocks used
                threshold_idx += 1
            last_idx = idx - 1

        x = self.residual_blocks[last_idx + 1 : ](x)
        y = self.output_layers(x)
        return y, len(output_indices) + 1

    def _initialize_weights(self):
        # initialize the input layers
        for name, layer in self.input_layers.named_children():
            if isinstance(layer, nn.Conv2d):
                # Kaiming normal initialization (He et al., 2015, Delving Deep into Rectifiers)
                nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0) # initalize the bias to zero if present

            elif isinstance(layer, nn.BatchNorm2d) and layer.affine:
                # Batch Normalization initialization
                nn.init.constant_(layer.weight, 1)  # gamma = 1
                nn.init.constant_(layer.bias, 0)    # beta = 0
        
        # the residual stages are initalized by themselves

        # initialize the output layers
        for name, layer in self.output_layers.named_children():
            if isinstance(layer, nn.Linear):
                # Xavier uniform initialization for the linear layer
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

    @property
    @override
    def device(self) -> torch.device:
        # Overrides TurnpikeNetwork.device.
        # Get the device of the model by checking the device of any parameter (e.g., conv1's weight)
        return next(self.parameters()).device
    
    @override
    def get_backbone_named_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        # Overrides TurnpikeNetwork.get_backbone_named_parameters.
        backbone_params = list(self.input_layers.named_parameters()) + list(self.residual_blocks.named_parameters()) + list(self.output_layers.named_parameters())
        return backbone_params
    
    @override
    def get_residual_blocks_named_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        # Overrides TurnpikeNetwork.get_residual_blocks_named_parameters.
        return list(self.residual_blocks.named_parameters())
    
    @override
    def get_input_layers_named_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        # Overrides TurnpikeNetwork.get_input_layers_named_parameters.
        return list(self.input_layers.named_parameters())
    
    @override
    def get_output_layers_named_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        # Overrides TurnpikeNetwork.get_output_layers_named_parameters.
        return list(self.output_layers.named_parameters())

    @override
    def freeze_backbone(self) -> None:
        # Overrides TurnpikeNetwork.freeze_backbone.
        self.frozen_backbone = True
        self.train(self.training)
        for name, param in self.get_backbone_named_parameters():
            param.requires_grad = False
    
    @override
    def train(self, mode: bool = True) -> None:
        # Overrides nn.Module.train for frozen-backbone BatchNorm handling.
        # Override the train method to freeze the batch norm statistics if the backbone is frozen
        super(PreActResNet, self).train(mode)
        if self.frozen_backbone and mode:
            # Freeze the batch norm stastistics if the backbone is frozen
            for name, module in self.input_layers.named_modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
            for name, module in self.residual_blocks.named_modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
            for name, module in self.output_layers.named_modules(): 
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()

    @override
    def get_early_exit_named_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        # Overrides TurnpikeNetwork.get_early_exit_named_parameters.
        if self.early_exits_shared_parameters:
            early_exit_params = []
        else:   
            # Get the parameters of the early exits, last early exit is equal to the output of the backbone network
            early_exit_params = [(name, param) for module in self.early_exits[:-1] for name, param in module.named_parameters()]

        return early_exit_params
    
    def load_initialization(self, checkpoint_path: str) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint['state_dict']
        new_state_dict = {key.replace("model.", ""): value for key, value in state_dict.items()}
        self.load_state_dict(new_state_dict, strict=True)

    @override
    def calculate_parameter_norms(self, normalize_by_num_parameters: bool = False, parameter_type: str = "") -> List[float]:
        # Overrides TurnpikeNetwork.calculate_parameter_norms.

        parameter_norms = []
        for rb_name, residual_block in self.residual_blocks.named_children():
            if isinstance(residual_block, (PreActBlock, PreActBottleneck)):
                # Only do this for the actual residual blocks
                parameter_list = [param.norm() ** 2 for name, param in residual_block.named_parameters() if re.search(parameter_type, name)]
                if len(parameter_list) > 0:
                    residual_block_norms_sum = torch.sum(torch.stack(parameter_list))
                else:
                    residual_block_norms_sum = torch.tensor(0.0)
                parameter_numels = [param.numel() for name, param in residual_block.named_parameters() if re.search(parameter_type, name)]
                if normalize_by_num_parameters:
                    if len(parameter_numels) > 0:
                        num_params = sum(parameter_numels)    
                        parameter_norms.append(residual_block_norms_sum.item() / num_params)
                    else:
                        parameter_norms.append(residual_block_norms_sum.item())
                else:
                    parameter_norms.append(residual_block_norms_sum.item())
        return parameter_norms

    def get_parameter_groups(self, lr: float, 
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
        """

        # determine the parameter groups to be optimized
        if hasattr(self, "get_early_exit_named_parameters"):
            early_exit_parameters = self.get_early_exit_named_parameters()
            if weight_decay_output_layers:
                backbone_parameters = self.get_backbone_named_parameters()
                backbone_parameters_weight_decay = [p for n, p in backbone_parameters if 'bias' not in n and 'bn' not in n and "shortcut" not in n] # not the bias and batch norm parameters
                backbone_parameters_no_weight_decay = [p for n, p in backbone_parameters if 'bias' in n or 'bn' in n or "shortcut" in n]
            else:
                residual_block_parameters = self.get_residual_blocks_named_parameters()
                backbone_parameters_weight_decay = [p for n, p in residual_block_parameters if 'bias' not in n and 'bn' not in n and "shortcut" not in n] # not the bias and batch norm parameters
                backbone_parameters_no_weight_decay = [p for n, p in residual_block_parameters if 'bias' in n or 'bn' in n or "shortcut" in n]
                backbone_parameters_no_weight_decay += list(self.input_layers.parameters())
                backbone_parameters_no_weight_decay += list(self.output_layers.parameters())
        else:
            backbone_parameters = self.parameters()
            backbone_parameters_weight_decay = backbone_parameters
            backbone_parameters_no_weight_decay = []
            early_exit_parameters = []


        if self.frozen_backbone:
            for p in backbone_parameters_weight_decay:
                assert not p.requires_grad  # should raise if any frozen param sneaked in
            for p in backbone_parameters_no_weight_decay:
                assert not p.requires_grad  # should raise if any frozen param sneaked in

            parameters = []
        else:
            parameters = [
                {
                    'params': backbone_parameters_weight_decay
                },
                {
                    'params': backbone_parameters_no_weight_decay,
                    'weight_decay': 0.0
                }
            ]

        if len(early_exit_parameters) > 0:
            if weight_decay_output_layers:
                if normalize_weight_decay:
                    weight_decay_early_exit_parameters = weight_decay * stage_cost_weight # scale the early-exit weight decay by the stage cost weight
                else:
                    weight_decay_early_exit_parameters = weight_decay
            else:
                weight_decay_early_exit_parameters = 0.0
            parameters += [
                {
                    'params': [p for n, p in early_exit_parameters if 'bias' not in n and 'bn' not in n],  
                    'weight_decay': weight_decay_early_exit_parameters, 
                    'lr': lr / stage_cost_weight if normalize_learning_rate and stage_cost_weight > 0 else lr
                },
                {
                    'params': [p for n, p in early_exit_parameters if 'bias' in n or 'bn' in n], 
                    'weight_decay': 0.0,
                    'lr': lr / stage_cost_weight if normalize_learning_rate and stage_cost_weight > 0 else lr
                }
            ]


        num_early_exit_parameters = 0
        num_backbone_parameters = 0
        total_params = 0
        for name, param in self.named_parameters():
            count = param.numel()
            #print(f"{name:40} | {count:10} params")
            total_params += count
            if "early_exit" in name:
                num_early_exit_parameters += count
            else:
                num_backbone_parameters += count
        print(f"Total number of parameters: {total_params} backbone {num_backbone_parameters} early exit {num_early_exit_parameters}")

        return parameters



def PreActResNet18():
    return PreActResNet(PreActBlock, [2,2,2,2])

def PreActResNet34():
    return PreActResNet(PreActBlock, [3,4,6,3])

def PreActResNet34TinyImageNet(**kwargs):
    return PreActResNet(PreActBlock, [3,4,6,3], num_classes=200,conv1_size=3, conv1_stride=2, **kwargs)

def PreActResNet110TinyImageNet(**kwargs):
    return PreActResNet(PreActBlock, [18, 18, 18], num_classes=200,conv1_size=3, conv1_stride=2, **kwargs)

def PreActResNet34Mnist(**kwargs):
    return PreActResNet(PreActBlock, [3,4,6,3], num_classes=10, num_color_chanels=1, **kwargs)

def PreActResNet34Cifar100(): # 34 layer network for CIFAR-100
    return PreActResNet(PreActBlock, [3,4,6,3], num_classes=100)

def PreActResNet50():
    return PreActResNet(PreActBottleneck, [3,4,6,3])

def PreActResNet101():
    return PreActResNet(PreActBottleneck, [3,4,23,3])

def PreActResNet152():
    return PreActResNet(PreActBottleneck, [3,8,36,3])

# CIFAR ResNets of He et al. (2016): n blocks per stage give 6n + 2 layers (n = 3, 5, 7, 9 -> 20, 32, 44, 56 layers)
def PreActResNetCifar20(**kwargs):
    return PreActResNet(PreActBlock, [3, 3, 3], conv1_size=3, pooling_after_conv1=False, conv1_num_filters=16, **kwargs)

def PreActResNetCifar32(**kwargs):
    return PreActResNet(PreActBlock, [5, 5, 5], conv1_size=3, pooling_after_conv1=False, conv1_num_filters=16, **kwargs)

def PreActResNetCifar44():
    return PreActResNet(PreActBlock, [7, 7, 7], conv1_size=3, pooling_after_conv1=False, conv1_num_filters=16)

def PreActResNetCifar56(**kwargs):
    return PreActResNet(PreActBlock, [9, 9, 9], conv1_size=3, pooling_after_conv1=False, conv1_num_filters=16, **kwargs)

def PreActResNetCifar56SeperateParameters():
    return PreActResNet(PreActBlock, [9, 9, 9], conv1_size=3, pooling_after_conv1=False, conv1_num_filters=16, early_exits_shared_parameters=False)

# n = 18 -> 110 layers
def PreActResNetCifar110(num_blocks=[18, 18, 18],**kwargs):
    return PreActResNet(PreActBlock, num_blocks, conv1_size=3, pooling_after_conv1=False, conv1_num_filters=16, **kwargs)

def PreActResNetCifar164(**kwargs):
    return PreActResNet(PreActBottleneck, [18, 18, 18], conv1_size=3, pooling_after_conv1=False, conv1_num_filters=16, **kwargs)

def PreActResNetCifar110Homogeneous(num_blocks=[54], conv1_num_filters=64, conv1_size=3, pooling_after_conv1=False, **kwargs):
    return PreActResNet(PreActBlock, num_blocks, conv1_size=conv1_size, pooling_after_conv1=pooling_after_conv1, conv1_num_filters=conv1_num_filters, **kwargs)

def PreActResNetCifar1001(conv1_size=3, num_blocks=[111, 111, 111], conv1_num_filters=16, **kwargs):
    return PreActResNet(PreActBottleneck, num_blocks=num_blocks, conv1_size=conv1_size, pooling_after_conv1=False, conv1_num_filters=conv1_num_filters, **kwargs)

def PreActResNetCifar1001Homogeneous(conv1_size=3, conv1_num_filters=16, num_color_chanels=3,**kwargs):
    return PreActResNet(PreActBottleneck, [333], relu_in=False, conv1_size=conv1_size, num_color_chanels=num_color_chanels, pooling_after_conv1=False, conv1_num_filters=conv1_num_filters, **kwargs)


def PreActResNetCifar100_110(**kwargs):
    return PreActResNet(PreActBlock, [18, 18, 18], num_classes=100, conv1_size=3, pooling_after_conv1=False, conv1_num_filters=16, **kwargs)

def PreActResNetCifar100_164(**kwargs):
    return PreActResNet(PreActBottleneck, [18, 18, 18], num_classes=100, conv1_size=3, pooling_after_conv1=False, conv1_num_filters=16, **kwargs)


# n = 200 -> 1202 layers
def PreActResNetCifar1202():
    return PreActResNet(PreActBlock, [200, 200, 200], conv1_size=3, pooling_after_conv1=False, conv1_num_filters=16)
