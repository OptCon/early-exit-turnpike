import torch
from torch.optim.lr_scheduler import _LRScheduler
import math

class WarmupMultiStepLR(_LRScheduler):
    def __init__(self, optimizer, milestones, gamma=0.1, num_warmup_epochs=1, warmup_lr=0.01, last_epoch=-1):
        """
        Arguments:
            optimizer (Optimizer): The optimizer to which the scheduler will be applied.
            milestones (list of int): List of epoch indices at which to reduce the learning rate.
            gamma (float, optional): Multiplicative factor of learning rate decay. Default: 0.1.
            num_warmup_epochs (int, optional): Number of warm-up epochs. Default: 1.
            warmup_lr (float, optional): Learning rate during warm-up. Default: 0.01.
            last_epoch (int, optional): The index of the last epoch. Default: -1.
        """
        self.milestones = milestones
        self.gamma = gamma
        self.num_warmup_epochs = num_warmup_epochs
        self.warmup_lr = warmup_lr


        super(WarmupMultiStepLR, self).__init__(optimizer, last_epoch)
        

    
    def get_lr(self):       
        # Apply warm-up phase
        if self.last_epoch < self.num_warmup_epochs:
            return [self.warmup_lr for _ in self.base_lrs]
        
        elif self.last_epoch == self.num_warmup_epochs:
            return self.base_lrs

        # Apply MultiStepLR after the warm-up period
        else:
            if self.last_epoch in self.milestones:
                lrs = [self.gamma * lr_i for lr_i in self.get_last_lr()]
            else:
                lrs = self.get_last_lr()
            return lrs

    def step(self, epoch=None):
        # Call the parent class step method to update the learning rate
        if epoch is not None:
            self.last_epoch = epoch
        super(WarmupMultiStepLR, self).step(epoch)

