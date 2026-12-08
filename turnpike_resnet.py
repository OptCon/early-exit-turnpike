from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import torch
import time
import torch.nn as nn
import lightning.pytorch as pl
import os
import torch.nn.functional as F
import pandas as pd
import argparse
import json
import sys
import traceback
from turnpike_network import TurnpikeNetwork
from epoch_status_logger import EpochStatusLogger
import resnet
from resnet import *
from datasets import *
import utils
import torch.multiprocessing as mp
import random
from matplotlib.ticker import MaxNLocator

class Learner(pl.LightningModule):
    def __init__(self, model: TurnpikeNetwork, 
                 train_trajectory=True, 
                 stage_cost_weight=0.0, 
                 discounting=1.0, 
                 discounting_type=None, 
                 optimizer_type="Adam", 
                 optimizer_options={"lr": 0.01, "weight_decay": 0.0001}, 
                 weight_decay_output_layers=True,
                 normalize_weight_decay=True,
                 normalize_learning_rate=True,                
                 lr_scheduler_type=None, 
                 lr_scheduler_options={}, 
                 plot_every_epochs=None, 
                 save_output_during_training=False, 
                 log_gradient_norm=False,
                 frozen_backbone=False):
        
        super().__init__()
        
        # Save the model and training configuration
        self.model = model
        self.train_trajectory = train_trajectory
        self.save_output_during_training = save_output_during_training
        self.train_step_outputs = []
        self.validation_step_outputs = []
        self.test_step_outputs = []
        self.optimizer_type = optimizer_type
        self.optimizer_options = dict(optimizer_options)
        self.weight_decay_output_layers = weight_decay_output_layers
        self.normalize_learning_rate = normalize_learning_rate
        self.normalize_weight_decay = normalize_weight_decay
        self.lr_scheduler_type = lr_scheduler_type
        self.lr_scheduler_options = dict(lr_scheduler_options)
        self.stage_cost_weight = stage_cost_weight
        self.discounting = discounting
        self.discounting_type = discounting_type
        self.plot_every_epochs = plot_every_epochs
        self.log_gradient_norm = log_gradient_norm
        self.frozen_backbone = frozen_backbone

        # Save hyperparameters except the model itself, which is saved separately
        self.save_hyperparameters(ignore=["model"])

        # Set the plots directory
        self.plots_dir = None

        if self.frozen_backbone and hasattr(self.model, "freeze_backbone"):
            self.model.freeze_backbone()


    def forward(self, x):
        return self.model(x)
    
    def accuracy(self, y_hat, y):
        probs = F.softmax(y_hat, dim=1)
        preds = torch.argmax(probs, dim=1)
        correct = (preds == y).sum()
        total = y.size(0)
        return correct / total

    def compute_weight_decay_term(self):
        optimizers = self.optimizers()  # returns one or more optimizers
        if not isinstance(optimizers, list):
            optimizers = [optimizers]

        total_weight_decay_term = 0.0

        for opt_idx, optimizer in enumerate(optimizers):
            for group_idx, group in enumerate(optimizer.param_groups):
                group_weight_decay_term = 0.0
                weight_decay = group.get("weight_decay", 0.0)

                for param in group["params"]:
                    if param.requires_grad:
                        param_norm_squared = param.norm() ** 2
                        group_weight_decay_term += weight_decay / 2 * param_norm_squared.item()

                total_weight_decay_term += group_weight_decay_term

        return total_weight_decay_term



    def loss(self, y_hat, y):
        return F.cross_entropy(y_hat, y)

    def loss_trajectory(self, y_hat_trajectory, y):
        y_hat = y_hat_trajectory[-1]

        loss_over_layers = torch.stack([F.cross_entropy(y_hat, y) for y_hat in y_hat_trajectory])
        if np.abs(self.stage_cost_weight) > 1e-9:
            if len(loss_over_layers[:-1]) > 0:
                stage_cost_discounted = torch.stack([self.discounting**i * loss 
                                    for i, loss in enumerate(reversed(loss_over_layers[:-1]))])
                stage_cost = torch.sum(stage_cost_discounted) 
            else:
                stage_cost = 0.0
            terminal_loss = F.cross_entropy(y_hat, y)

            loss = self.stage_cost_weight * stage_cost +  terminal_loss
            if self.discounting_type == "normalize":
                total_weight = 1 + self.stage_cost_weight * np.sum([self.discounting**i 
                                                                    for i, _ in enumerate(reversed(loss_over_layers[:-1]))])
                loss = loss / total_weight
        else:
            loss = nn.functional.cross_entropy(y_hat, y)

            terminal_loss = loss

        return loss, terminal_loss, loss_over_layers

    def training_step(self, batch, batch_idx):
        x, y = batch

        if self.train_trajectory:
            y_hat_trajectory = self.model.forward_trajectory(x)
            loss, terminal_loss, loss_trajectory = self.loss_trajectory(y_hat_trajectory, y)
            acc_trajectory = [self.accuracy(y_hat_i, y) for y_hat_i in y_hat_trajectory]
            y_hat = y_hat_trajectory[-1]

        else:
            y_hat = self.model(x)
            loss = self.loss(y_hat, y)
            terminal_loss = loss

        acc = self.accuracy(y_hat, y)

        weight_decay_term = self.compute_weight_decay_term()

        self.log('loss', loss, on_epoch=True, on_step=False, logger=True)
        self.log("loss_weight_decay", loss + weight_decay_term, on_epoch=True, on_step=False, logger=True)
        self.log('terminal_loss', terminal_loss, on_epoch=True, on_step=False, logger=True)
        self.log('terminal_accuracy', acc, logger=True,on_epoch=True, on_step=False, prog_bar=True)
        outputs = {'loss': loss, 'terminal_loss': terminal_loss, 'terminal_accuracy': acc,  'batch_size': x.size(0)}

        if self.train_trajectory:
            for i, loss_trajectory_i in enumerate(loss_trajectory):
                self.log(f"loss_trajectory/rb_{i}", loss_trajectory_i, prog_bar=False, logger=True, on_epoch=True, on_step=False)
            for i, acc_trajectory_i in enumerate(acc_trajectory):
                self.log(f"accuracy_trajectory/rb_{i}", acc_trajectory_i, prog_bar=False, logger=True, on_epoch=True, on_step=False)
        
            outputs['loss_trajectory'] = loss_trajectory
            outputs['accuracy_trajectory'] = acc_trajectory
        
        if self.save_output_during_training:
            self.train_step_outputs.append(outputs)
        return outputs

    def validation_step(self, val_batch, batch_idx):
        x, y = val_batch
        if self.train_trajectory:
            y_hat_trajectory = self.model.forward_trajectory(x)
            loss, terminal_loss, loss_trajectory = self.loss_trajectory(y_hat_trajectory, y)
            val_accuracy_trajectory = torch.stack([self.accuracy(y_hat_i, y) for y_hat_i in y_hat_trajectory])
            y_hat = y_hat_trajectory[-1]
        else:
            y_hat = self.model(x)
            loss = self.loss(y_hat, y)
            terminal_loss = loss

        acc = self.accuracy(y_hat, y)
        
        self.log('val_loss', loss, logger=True, on_epoch=True, on_step=False)
        self.log('val_terminal_loss', terminal_loss, logger=True, on_epoch=True, on_step=False)
        self.log('val_terminal_accuracy', acc, on_epoch=True, on_step=False, prog_bar=True, logger=True)
        output =  {'val_loss': loss, 'val_terminal_loss': terminal_loss, 'val_terminal_accuracy': acc, 'batch_size': x.size(0)}

        if self.train_trajectory:
            for i, val_accuracy_trajectory_i in enumerate(val_accuracy_trajectory):
                self.log(f"val_accuracy_trajectory/rb_{i}", val_accuracy_trajectory_i, prog_bar=False, logger=True, on_epoch=True, on_step=False)
            for i, val_accuracy_trajectory_i in enumerate(loss_trajectory):
                self.log(f"val_loss_trajectory/rb_{i}", val_accuracy_trajectory_i, prog_bar=False, logger=True, on_epoch=True, on_step=False)

            output['val_loss_trajectory'] = loss_trajectory 
            output['val_accuracy_trajectory'] = val_accuracy_trajectory

        if self.save_output_during_training:
            self.validation_step_outputs.append(output)
        return output
    
    def on_after_backward(self):
        if self.log_gradient_norm:
            # log gradient norm after backward but before optimizer step
            max_grad_norm = max(
                (param.grad.norm().item() for param in self.parameters() if param.grad is not None),
                default=0.0  # Handle case where all gradients are None
            )
            self.log("grad_norm_before", max_grad_norm, on_step=True, on_epoch=False)

    def test_step(self, test_batch, batch_idx):
        x, y = test_batch

        if self.train_trajectory:
            y_hat_trajectory = self.model.forward_trajectory(x)
            loss, terminal_loss, loss_over_layers = self.loss_trajectory(y_hat_trajectory, y)
        else:
            y_hat = self.model(x)
            loss = self.loss(y_hat, y)
            terminal_loss = loss

        output =  {'test_loss': loss, 'test_terminal_loss': terminal_loss, 'batch_size': x.size(0)}
        self.log("test_loss", loss, logger=True, prog_bar=False, on_epoch=True, on_step=False)
        self.log("test_loss_terminal", terminal_loss, logger=True, prog_bar=False, on_step=False, on_epoch=True)
        if self.save_output_during_training:
            self.test_step_outputs.append(output)
        return output

    def on_train_epoch_end(self):
        if self.save_output_during_training:
            outputs = self.train_step_outputs

            total_data_size = np.sum([x['batch_size'] for x in outputs])

            avg_loss = torch.stack([x['loss'] * x['batch_size'] for x in outputs]).sum() / total_data_size
            avg_terminal_loss = torch.stack([x['terminal_loss'] * x['batch_size'] for x in outputs]).sum() / total_data_size
            avg_terminal_accuracy = torch.stack([x['terminal_accuracy'] * x['batch_size'] for x in outputs]).sum() / total_data_size

            self.log('avg_loss', avg_loss, logger=True, on_epoch=True, on_step=False)
            self.log('avg_terminal_loss', avg_terminal_loss, logger=True, on_epoch=True, on_step=False,)
            self.log('avg_terminal_accuracy', avg_terminal_accuracy, on_epoch=True, on_step=False, prog_bar=True, logger=True)
            
            if self.train_trajectory:
                avg_loss_trajectory = torch.stack([x['loss_trajectory'] * x['batch_size'] for x in outputs]).sum(dim=0) / total_data_size
                avg_accuracy_trajectory = torch.stack([x['accuracy_trajectory'] * x['batch_size']for x in outputs]).sum(dim=0) / total_data_size
            
                for i, avg_loss_trajectory_i in enumerate(avg_loss_trajectory):
                    self.log(f"avg_loss_trajectory/rb_{i}", avg_loss_trajectory_i, prog_bar=False, logger=True, on_epoch=True, on_step=False)

                for i, avg_accuracy_trajectory_i in enumerate(avg_accuracy_trajectory):
                    self.log(f"avg_accuracy_trajectory/rb_{i}", avg_accuracy_trajectory_i, prog_bar=False, logger=True, on_epoch=True, on_step=False)
            self.train_step_outputs.clear()

        if self.plot_every_epochs is None:
            # Ensure the interval is at least 1 to avoid division issues
            interval = max(1, self.trainer.max_epochs // 10)
        else:
            interval = self.plot_every_epochs

        if self.current_epoch % interval == 0 and self.train_trajectory:
            self.evaluate_plot_over_layers(self.trainer.datamodule, train_finished=False)

    def on_validation_epoch_end(self):
        if self.save_output_during_training:
            outputs = self.validation_step_outputs

            total_data_size = np.sum([x['batch_size'] for x in outputs])
            avg_val_loss = torch.stack([x['val_loss'] * x['batch_size'] for x in outputs]).sum() / total_data_size
            avg_val_terminal_loss = torch.stack([x['val_terminal_loss'] * x['batch_size'] for x in outputs]).sum() / total_data_size
            avg_val_terminal_accuracy = torch.stack([x['val_terminal_accuracy'] * x['batch_size'] for x in outputs]).sum() / total_data_size
            
            self.log('avg_val_loss', avg_val_loss, logger=True, on_epoch=True, on_step=False)
            self.log('avg_val_terminal_loss', avg_val_terminal_loss, logger=True, on_epoch=True, on_step=False)
            self.log('avg_val_terminal_accuracy', avg_val_terminal_accuracy, on_epoch=True, on_step=False, logger=True, prog_bar=True)
            
            if self.train_trajectory:
                avg_val_loss_trajectory = torch.stack([x['val_loss_trajectory'] * x['batch_size'] for x in outputs]).sum(dim=0) / total_data_size
                avg_val_accuracy_trajectory = torch.stack([x['val_accuracy_trajectory'] * x['batch_size'] for x in outputs]).sum(dim=0) / total_data_size

                for i, avg_val_loss_trajectory_i in enumerate(avg_val_loss_trajectory):
                    self.log(f"avg_val_loss_trajectory/rb_{i}", avg_val_loss_trajectory_i, prog_bar=False, logger=True, on_epoch=True, on_step=False)
                for i, avg_val_accuracy_trajectory_i in enumerate(avg_val_accuracy_trajectory):
                    self.log(f"avg_val_accuracy_trajectory/rb_{i}", avg_val_accuracy_trajectory_i, prog_bar=False, logger=True, on_epoch=True, on_step=False)
            self.validation_step_outputs.clear()

    def on_test_epoch_end(self):
        if self.save_output_during_training:
            outputs = self.test_step_outputs
            
            total_data_size = np.sum([x['batch_size'] for x in outputs])
            avg_test_loss = torch.sum([x['test_loss'] * x['batch_size'] for x in outputs]) / total_data_size
            avg_test_terminal_loss = torch.sum([x['test_terminal_loss'] * x['batch_size'] for x in outputs]) / total_data_size

            self.log('avg_test_loss', avg_test_loss, on_epoch=True, on_step=False, logger=True)
            self.log('avg_test_terminal_loss', avg_test_terminal_loss, on_epoch=True,  on_step=False, logger=True)

            self.test_step_outputs.clear()

    def configure_optimizers(self):
        # determine the parameter groups to be optimized
        optimizer_options = dict(self.optimizer_options)

        if "weight_decay" not in optimizer_options:
            optimizer_options["weight_decay"] = 0.0

        # depending on the network architecture, the learning rate needs to be set differently for early exit parameters, this is handled by this function
        parameters = self.model.get_parameter_groups(lr=self.optimizer_options["lr"],
                                                    weight_decay=self.optimizer_options["weight_decay"],
                                                    stage_cost_weight=self.stage_cost_weight,
                                                    normalize_weight_decay=self.normalize_weight_decay,
                                                    normalize_learning_rate=self.normalize_learning_rate,
                                                    weight_decay_output_layers=self.weight_decay_output_layers)

        # Configure the optimizer
        optimizer = self._get_optimizer(parameters)
        optimizer_config = {
            'optimizer': optimizer
        }

        lr_scheduler_options = self._get_lr_scheduler(optimizer, self.lr_scheduler_type, self.lr_scheduler_options)
        if len(lr_scheduler_options) > 0:
            optimizer_config["lr_scheduler"] = lr_scheduler_options

        return optimizer_config

    def _get_optimizer(self, parameters):
        # Configure the optimizer
        if self.optimizer_type == "Adam":
            optimizer = torch.optim.Adam(parameters, **self.optimizer_options)
        elif self.optimizer_type == "AdamW":
            optimizer = torch.optim.AdamW(parameters, **self.optimizer_options)
        elif self.optimizer_type == "RMSprop":
            optimizer = torch.optim.RMSprop(parameters, **self.optimizer_options)
        elif self.optimizer_type == "SGD":
            if "nesterov" not in self.optimizer_options:
                self.optimizer_options["nesterov"] = True
            if "momentum" not in self.optimizer_options:
                self.optimizer_options["momentum"] = 0.9

            optimizer = torch.optim.SGD(parameters, **self.optimizer_options)
        else:
            raise ValueError(f"No such optimizer {self.optimizer_type}")

        return optimizer
    
    def _get_lr_scheduler(self, optimizer, lr_scheduler_type, lr_scheduler_options):
       # Configure the lr scheduler
        if lr_scheduler_type is None:
            # Set up the ReduceLROnPlateau scheduler using lr_scheduler_options
            scheduler = None
            learning_rate_scheduler_config = {}

        elif lr_scheduler_type == "SequentialLR":
                # Expecting a list of schedulers in lr_scheduler_options["schedulers"]
                scheduler_defs = lr_scheduler_options.get("schedulers", [])
                milestones = lr_scheduler_options.get("milestones", [])

                if not scheduler_defs or not milestones:
                    raise ValueError("SequentialLR requires 'schedulers' and 'milestones' in options.")

                schedulers = []
                for sched_def in scheduler_defs:
                    sub_type = sched_def["lr_scheduler_type"]
                    sub_options = sched_def.get("lr_scheduler_options", {})
                    # Recursively create the scheduler and extract the actual PyTorch scheduler object
                    sub_sched_config = self._get_lr_scheduler(optimizer, sub_type, sub_options)
                    schedulers.append(sub_sched_config["scheduler"])

                scheduler = torch.optim.lr_scheduler.SequentialLR(
                    optimizer, schedulers=schedulers, milestones=milestones
                )

                learning_rate_scheduler_config = {
                    'scheduler': scheduler,
                    'interval': 'epoch',
                    'frequency': 1,
        }
        elif lr_scheduler_type == "ConstantLR":
            scheduler = torch.optim.lr_scheduler.ConstantLR(
                optimizer, **lr_scheduler_options
            )
            learning_rate_scheduler_config = {
                "scheduler": scheduler,
                "interval": "epoch",  # Update LR per epoch
                "frequency": 1,
            }
        elif lr_scheduler_type == "LinearLR":
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer, **lr_scheduler_options
            )
            learning_rate_scheduler_config = {
                "scheduler": scheduler, 
                "interval": "epoch",  # Update LR per epoch
                "frequency": 1,
            }
        elif lr_scheduler_type == "CosineAnnealingLR":
            if "T_max" not in lr_scheduler_options:
                lr_scheduler_options["T_max"] = self.trainer.max_epochs

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, 
                **lr_scheduler_options
            )
            learning_rate_scheduler_config = {
                'scheduler': scheduler,
                'interval': 'epoch',  # Update LR per epoch
                'frequency': 1,
            }

        elif lr_scheduler_type == "WarmupCosineAnnealingLR":
            opts = dict(lr_scheduler_options)

            warmup_epochs = opts.pop("warmup_epochs", 5)
            warmup_start_factor = opts.pop("warmup_start_factor", 1e-3)
            eta_min = opts.pop("eta_min", 1e-5)

            max_epochs = self.trainer.max_epochs

            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=warmup_start_factor,
                end_factor=1.0,
                total_iters=warmup_epochs,
            )

            cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max_epochs - warmup_epochs,
                eta_min=eta_min,
                **opts,
            )

            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_epochs],
            )

            learning_rate_scheduler_config = {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            }
        elif lr_scheduler_type == "MultiStepLR":
            if "milestones" not in lr_scheduler_options:
                # Default milestones as in He et al. (2016): divide the lr by 10 at 50% and 75% of training
                lr_scheduler_options["milestones"] = [int(0.5*self.trainer.max_epochs), int(0.75*self.trainer.max_epochs)]
            if "gamma" not in lr_scheduler_options:
                lr_scheduler_options["gamma"] = 0.1
            
        
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, **lr_scheduler_options)

            learning_rate_scheduler_config = {
                'scheduler': scheduler,
                'interval': 'epoch',  # Update LR per epoch
                'frequency': 1,
            }
        elif lr_scheduler_type == "WarmupMultiStepLR":
            if "milestones" not in lr_scheduler_options:
                # Default milestones as in He et al. (2016): divide the lr by 10 at 50% and 75% of training
                lr_scheduler_options["milestones"] = [int(0.5*self.trainer.max_epochs), int(0.75*self.trainer.max_epochs)]
            if "gamma" not in self.lr_scheduler_options:
                lr_scheduler_options["gamma"] = 0.1
            if "num_warmup_epochs" not in lr_scheduler_options:
                lr_scheduler_options["num_warmup_epochs"] = 1
            # Warm-up as in He et al. (2016): lr 0.01 for the first num_warmup_epochs, then the base lr
            scheduler = utils.WarmupMultiStepLR(optimizer, **lr_scheduler_options)

            learning_rate_scheduler_config= {
                'scheduler': scheduler,
                'interval': 'epoch',  # Update LR per epoch
                'frequency': 1,
            }

        elif lr_scheduler_type == "ReduceLROnPlateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 
                **lr_scheduler_options)
            
            learning_rate_scheduler_config = {
                'scheduler': scheduler,
                'monitor': 'val_terminal_loss',  # Monitor validation terminal loss
            }
        
        return learning_rate_scheduler_config

    def on_train_end(self):
        self.logger.log_graph(self.model)

        if self.train_trajectory:
            self.evaluate_plot_over_layers(self.trainer.datamodule, add_tensorboard=True, train_finished=False)

    def evaluate_plot_over_layers(self, datamodule, add_tensorboard=False, train_finished=True, full_early_exit=True):
        """Evaluate the network layer-wise and save the per-layer metrics behind the paper figures.

        Writes to `self.plots_dir` (`<log_dir>/plots` during training, `plots_best` after training):
          - accuracy_trajectory_<epoch>.csv, loss_trajectory_<epoch>_logarithmic.csv,
            entropy_trajectory_<epoch>.csv: per-layer train/test metrics.
          - l1_distance_trajectory_<epoch>.csv: L1 distance of each exit's softmax to the final one
            (SDN confusion), split by final correct/false classification.
          - loss_trajectory_early_exits_<epoch>_.csv, entropy_trajectory_early_exits_<epoch>_.csv:
            per-layer loss/entropy split by final correct/false classification.
          - if train_finished: early_exit_similarity_thresholds_results_full_{standard,max_softmax}_untimed.json,
            early-exit accuracy and depth for a sweep of entropy / max softmax thresholds.
        """
        # Create the 'plots' subfolder within the experiment directory
        if self.plots_dir is None:
            experiment_dir = self.logger.log_dir
            self.plots_dir = os.path.join(experiment_dir, 'plots')
            os.makedirs(self.plots_dir, exist_ok=True)

        if train_finished:
            self._turnpike_similarity_early_exit_thresholds(datamodule, full_early_exit=full_early_exit, criterion="standard", timed=False)
            self._turnpike_similarity_early_exit_thresholds(datamodule, full_early_exit=full_early_exit, criterion="max_softmax", timed=False)

        self._plot_loss_over_layers(datamodule, color_background=False, add_tensorboard=add_tensorboard)
        self._plot_accuracy_over_layers(datamodule, color_background=False, add_tensorboard=add_tensorboard)
        self._plot_entropy_over_layers(datamodule, color_background=False, add_tensorboard=add_tensorboard)
        self._plot_final_prediction_l1_distance_over_layers(datamodule, color_background=False, add_tensorboard=add_tensorboard)

        # Loss and entropy conditioned on the classification by the final output.
        self._plot_loss_over_layers_early_exits(datamodule, color_background=False, add_tensorboard=add_tensorboard, classify_intermediate=False)
        self._plot_entropy_over_layers_early_exits(datamodule, color_background=False, add_tensorboard=add_tensorboard, classify_intermediate=False)

    def _turnpike_similarity_early_exit_thresholds(self, datamodule, full_early_exit=True, output_indices=None, criterion="standard", timed=True):
        
        if criterion == "standard":
            # entropy based criterion
            thresholds = [0.001, 0.01, 0.1, 0.2, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            pass
        elif criterion == "max_softmax":
            # 1 - max softmax probability based criterion
            thresholds = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5]
            pass
        else:
            raise ValueError(f"No such criterion {criterion}")

        
        results_train = {}
        results_val = {}
        for threshold in thresholds:
            print(f"Evaluating early exit with threshold {threshold} for criterion {criterion} and full_early_exit {full_early_exit} and output_indices {output_indices}")
            results_train_threshold = self.evaluate_early_exit_threshold_trajectory(datamodule, threshold, data="train", add_tensorboard=False, full_early_exit=full_early_exit, output_indices=output_indices, criterion=criterion, timed=timed)
            results_val_threshold = self.evaluate_early_exit_threshold_trajectory(datamodule, threshold, data="val", add_tensorboard=False, full_early_exit=full_early_exit, output_indices=output_indices, criterion=criterion, timed=timed)

            results_train[threshold] = results_train_threshold
            results_val[threshold] = results_val_threshold
        
        # Save results as json
        results_file_name = f"early_exit_similarity_thresholds_results_" + ("partial" if not full_early_exit else "full")  + "_" + criterion + ("" if timed else "_untimed")
        with open(os.path.join(self.plots_dir, results_file_name + ".json"), 'w') as f:
            json.dump({
                "results_train": results_train,
                "results_val": results_val
            }, f, indent=4)


    def evaluate_early_exit_threshold_trajectory(self, datamodule, threshold_trajectory, data="train", add_tensorboard=False, full_early_exit=True, color_background=True, output_indices=None, criterion="standard", timed=True, histogram=False):
        dataloader = datamodule.train_dataloader() if data == "train" else datamodule.val_dataloader()
        
        start_time_non_parallel = time.time()
        accuracy, time_per_sample, num_rb, num_rbs_histogram = self._calculate_early_exit_metrics(dataloader, 
                                                                                                  threshold_trajectory, 
                                                                                                  parallel=False, 
                                                                                                  full_early_exit=full_early_exit, 
                                                                                                  criterion=criterion, 
                                                                                                  output_indices=output_indices,
                                                                                                  timed=timed,
                                                                                                  histogram=histogram)
        end_time_non_parallel = time.time()
        print(f"Non-parallel runtime for threshold for {data} data {threshold_trajectory} criterion {criterion}: {time_per_sample} seconds, residual blocks {num_rb}, accuracy: {accuracy}")

        num_layers = len(self.model.early_exits)
        if output_indices is None:
            # A bucket for each layer
            layers_idxs = np.array(list(range(num_layers))) - 0.5
        else:
            layers_idxs = np.array(output_indices) - 0.5
        fig, axs = plt.subplots()

        if color_background:
            self._color_background_residual_stages(axs, self.model.num_blocks)

        # Compare to standard forward pass
        if timed:
            accuracy_standard, time_per_sample_standard = self._calculate_standard_forward_metrics(dataloader)
        else:
            accuracy_standard = 0.0
            time_per_sample_standard = 1.0
        axs.set_xlabel("$k$ (residual block index)")
        axs.set_ylabel("Number of samples exiting")
        axs.grid()
        axs.xaxis.set_major_locator(MaxNLocator(integer=True))

        if histogram:
            axs.hist(num_rbs_histogram, bins=layers_idxs, color='blue', alpha=0.35, label='All samples')
        axs.set_xlim(0, num_layers)
        # Add statistics text
        stats_text = f'Mean: {num_rb:.2f}'
        stats_text += f"\nTime {time_per_sample} s/sample"
        stats_text += f'\nAccuracy: {accuracy:.3f}'
        stats_text += f"\nTime standard: {time_per_sample_standard} s/sample"
        stats_text += f'\nAccuracy standard: {accuracy_standard:.3f}'
        stats_text += f"\nTime ratio: {time_per_sample / time_per_sample_standard:.3f}"
        
        print(stats_text)

        axs.text(0.02, 0.98, stats_text, transform=axs.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        fig.tight_layout()
        
        output_indices_str = ""
        if output_indices is not None:
            output_indices_str = '_' + '_'.join(str(x) for x in output_indices)
        if isinstance(threshold_trajectory, float):
            threshold_str = f"_{threshold_trajectory}"
        else:
            threshold_str = ""

        image_name = f"early_exiting_histogram_{self.current_epoch}_" + ("partial" if not full_early_exit else "full")  + ("_blocks_background" if color_background else "") + "_" + data + output_indices_str + "_" + criterion + ("" if timed else "_untimed") + threshold_str
        fig.savefig(os.path.join(self.plots_dir, image_name + ".pdf"))
        fig.savefig(os.path.join(self.plots_dir, image_name + ".png"))

        if add_tensorboard:
            self.logger.experiment.add_figure(f"Early Exit Histogram " + data + " " + criterion, fig)
        plt.close(fig)

        if output_indices is None:
            active_thresholds = threshold_trajectory
        else:    
            active_thresholds = [th for i, th in enumerate(threshold_trajectory) if i in output_indices]



        # Save results as pandas DataFrame
        results_dict = {
            'thresholds': active_thresholds,
            'accuracy': [accuracy],
            'time_per_sample': [time_per_sample],
            'num_rb': [num_rb],
            'accuracy_standard': [accuracy_standard],
            'time_per_sample_standard': [time_per_sample_standard],
            'time_ratio': [time_per_sample / time_per_sample_standard]
        }

        if histogram:
            num_rbs_histogram_proper = np.zeros(num_layers, dtype=int)
            for exit_depth in num_rbs_histogram:
                num_rbs_histogram_proper[exit_depth] += 1
            num_rbs_histogram_proper = num_rbs_histogram_proper.tolist()
            results_dict['num_rbs_histogram'] = num_rbs_histogram_proper
        if output_indices is not None:
            results_dict['output_indices'] = [output_indices]


        # save dict as json
        results_file_name = f"early_exit_histogram_results_{self.current_epoch}_" + ("partial" if not full_early_exit else "full") + "_" + data + output_indices_str + "_" + criterion + ("" if timed else "_untimed") + threshold_str

        with open(os.path.join(self.plots_dir, results_file_name + ".json"), 'w') as f:
            json.dump(results_dict, f, indent=4)

        return results_dict

    def _calculate_standard_forward_metrics(self, dataloader, parallel=False, full_early_exit=True):
        correct_samples = 0
        total_time = 0.0
        total_samples = 0

        sampled_batch_indices = None
        if full_early_exit:
            pass
        else:
            # Randomly sample 1% of the batches without materializing the full dataloader.
            total_batches = len(dataloader)
            subset_batches = max(1, int(0.01 * total_batches))  # Ensure at least 1 batch is processed
            my_rng = random.Random(42)  # Use the seed for reproducibility
            sampled_batch_indices = set(my_rng.sample(range(total_batches), subset_batches))

        self.model.eval()

        if parallel:
            model_device_before = self.model.device
            self.model.cpu()
            
            self.model.share_memory()

            pool = mp.Pool(mp.cpu_count())
            results_mp = []

            for batch_idx, batch in enumerate(dataloader):
                if sampled_batch_indices is not None and batch_idx not in sampled_batch_indices:
                    continue
                results_mp.append(pool.apply_async(Learner.process_batch_standard_forward, args=(batch, self.model)))

            pool.close()
            pool.join()
            self.model.to(model_device_before)
            results = [result.get() for result in results_mp]

        else:
            results = []
            for batch_idx, batch in enumerate(dataloader):
                if sampled_batch_indices is not None and batch_idx not in sampled_batch_indices:
                    continue
                results.append(Learner.process_batch_standard_forward(batch, self.model))

        for result in results:
            samples, correct, time = result
            correct_samples += correct
            total_time += time
            total_samples += samples

        accuracy = correct_samples / total_samples
        sample_time = total_time / total_samples

        self.model.train()


        return accuracy, sample_time


    def _calculate_early_exit_metrics(self, dataloader, threshold, parallel=False, full_early_exit=True, criterion="standard", output_indices=None, timed=True, histogram=True):
        correct_samples = 0
        total_time = 0.0
        total_samples = 0
        average_num_residual_blocks = 0
        num_rbs_histogram = []

        self.model.eval()

        sampled_batch_indices = None
        if full_early_exit:
            pass
        else:
            # Randomly sample 1% of the batches without materializing the full dataloader.
            total_batches = len(dataloader)
            subset_batches = max(1, int(0.01 * total_batches))  # Ensure at least 1 batch is processed
            my_rng = random.Random(42)  # Use the seed for reproducibility
            sampled_batch_indices = set(my_rng.sample(range(total_batches), subset_batches))

        if parallel:
            print(f"Processing streamed batches in parallel with multiprocessing...")
            model_device_before = self.model.device
            self.model.cpu()
            
            self.model.share_memory()

            pool = mp.Pool(mp.cpu_count())
            results_mp = []

            for batch_idx, batch in enumerate(dataloader):
                if sampled_batch_indices is not None and batch_idx not in sampled_batch_indices:
                    continue
                if timed:
                    results_mp.append(pool.apply_async(Learner.process_batch_early_exit, args=(batch, self.model, threshold, criterion, output_indices)))
                else:
                    results_mp.append(pool.apply_async(Learner.process_batch_early_exit_no_time, args=(batch, self.model, threshold, criterion, output_indices, histogram)))

            pool.close()
            pool.join()
            self.model.to(model_device_before)
            results = [result.get() for result in results_mp]

        else:
            results = []
            for batch_idx, batch in enumerate(dataloader):
                if sampled_batch_indices is not None and batch_idx not in sampled_batch_indices:
                    continue
                if timed:
                    results.append(Learner.process_batch_early_exit(batch, self.model, threshold, criterion=criterion, output_indices=output_indices))
                else:
                    results.append(Learner.process_batch_early_exit_no_time(batch, self.model, threshold, criterion=criterion, output_indices=output_indices, histogram=histogram))

        for result in results:
            samples, correct, num_rb, time, num_rbs_histogram_batch = result
            correct_samples += correct
            total_time += time
            total_samples += samples
            average_num_residual_blocks += num_rb
            if histogram:
                num_rbs_histogram.extend(num_rbs_histogram_batch)

        accuracy = correct_samples / total_samples
        sample_time = total_time / total_samples
        average_num_residual_blocks = average_num_residual_blocks / total_samples
        
        self.model.train()


        return accuracy, sample_time, average_num_residual_blocks, num_rbs_histogram

    @staticmethod
    def process_batch_early_exit(batch, model, threshold, criterion="standard", output_indices=None):
        """
        Function to calculate metrics for a single batch with early exiting. 
        This function is designed to be called in parallel across multiple batches, hence, static method.
        """
        x, y = batch
        total_samples = y.size(0)
        correct_samples = 0
        total_time = 0.0
        num_rb = 0
        num_rbs_histogram = []
        x = x.to(model.device)
        y = y.to(model.device)

        with torch.no_grad():
            for i in range(x.size(0)):
                start_time = time.time()
                y_hat, num_rb_propagated = model.forward_early_exits(x[i].unsqueeze(0), threshold=threshold, criterion=criterion, output_indices=output_indices)
                end_time = time.time()

                correct_samples += int(torch.sum(torch.argmax(y_hat, dim=1) == y[i]).item())
                num_rb += num_rb_propagated
                total_time += (end_time - start_time)
                num_rbs_histogram.append(num_rb_propagated)

        return total_samples, correct_samples, num_rb, total_time, num_rbs_histogram

    @staticmethod
    def process_batch_early_exit_no_time(batch, model, threshold, criterion="standard", output_indices=None, histogram=True):
        """
        Function to calculate metrics for a single batch with early exiting.
        This function is designed to be called in parallel across multiple batches, hence, static method.
        """
        x, y = batch

        x = x.to(model.device)
        y = y.to(model.device)

        total_samples = y.size(0)
        correct_samples = 0
        total_time = 0.0
        num_rb = 0
        num_rbs_histogram = []

        # Reshape threshold to a list if needed
        if not isinstance(threshold, (list, tuple)):
            threshold = [threshold] * (len(model.residual_blocks) + 1)

        # Find the correct criterion function
        criteria_dict = {
            "standard": early_exit_criterion_entropy,
            "max_softmax": early_exit_criterion_inv_max_probability,
        }

        early_exit_criterion = criteria_dict.get(criterion, None)
        if early_exit_criterion is None:
            raise ValueError(f"Unknown early-exit criterion: {criterion}")

        with torch.no_grad():
            y_hat_trajectory = model.forward_trajectory(x)


            # Each element should have shape [batch_size, num_classes]
            y_hat_tensor = torch.stack(y_hat_trajectory, dim=0)
            # shape: [N, batch_size, num_classes]

            # Each criterion output should have shape [batch_size]
            criterion_trajectory = [
                early_exit_criterion(y_hat, threshold).bool()
                for y_hat, threshold in zip(y_hat_trajectory, threshold)
            ]

            criterion_tensor = torch.stack(criterion_trajectory, dim=0)
            # shape: [N, batch_size]

            # Whether each sample ever satisfies the criterion
            has_exit = criterion_tensor.any(dim=0)
            # shape: [batch_size]

            # First index where criterion is True
            # For all-False samples, argmax returns 0, so we fix those below
            first_exit_idx = criterion_tensor.float().argmax(dim=0)
            # shape: [batch_size]

            # If no exit criterion is satisfied, store len(y_hat_trajectory)
            num_layers = len(y_hat_trajectory) -1 # this is the number of blocks + 1 (final output)

            early_exit_depth = torch.where(
                has_exit,
                first_exit_idx,
                torch.full_like(first_exit_idx, num_layers),
            )
            # shape: [batch_size]

            batch_indices = torch.arange(total_samples, device=model.device)

            selected_y_hat = y_hat_tensor[
                early_exit_depth,
                batch_indices,
                :
            ]
            # shape: [batch_size, num_classes]

            predictions = torch.argmax(selected_y_hat, dim=1)

            correct_samples = int((predictions == y).sum().item())

            # Sum of propagated depths over all samples
            num_rb = int(early_exit_depth.sum().item())

            # Per-sample propagated depths
            num_rbs_histogram = early_exit_depth.detach().cpu().tolist() if histogram else None

        return total_samples, correct_samples, num_rb, total_time, num_rbs_histogram

    @staticmethod
    def process_batch_standard_forward(batch, model):
        """
        Function to calculate metrics for a single batch without early exiting.
        This function is designed to be called in parallel across multiple batches, hence, static method.
        """
        x, y = batch
        total_samples = y.size(0)
        correct_samples = 0
        total_time = 0.0
        x = x.to(model.device)
        y = y.to(model.device)

        with torch.no_grad():
            for i in range(x.size(0)):
                start_time = time.time()
                y_hat = model.forward(x[i].unsqueeze(0))
                end_time = time.time()

                correct_samples += int(torch.sum(torch.argmax(y_hat, dim=1) == y[i]).item())
                total_time += (end_time - start_time)

        return total_samples, correct_samples, total_time


    def _plot_accuracy_over_layers(self, datamodule, color_background=True, add_tensorboard=False):
        accuracy_trajectory_train = self._calcualte_accuracy_trajectory(datamodule.train_dataloader())
        accuracy_trajectory_val = self._calcualte_accuracy_trajectory(datamodule.val_dataloader())

        fig, axs = plt.subplots()

        axs.plot(accuracy_trajectory_train, label='Train')
        axs.plot(accuracy_trajectory_val, label='Test')

        if color_background:
            self._color_background_residual_stages(axs, self.model.num_blocks)

        axs.set_xlabel("$k$ (residual block)")
        axs.set_ylabel(r'$\mathcal{A}(x)$')
        axs.legend()
        axs.grid()
        axs.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(accuracy_trajectory_train) > 1:
            axs.set_xlim(0, len(accuracy_trajectory_train) - 1)

        image_name = f"accuracy_trajectory_{self.current_epoch}" + ("_blocks_background" if color_background else "")

        fig.tight_layout()
        fig.savefig(os.path.join(self.plots_dir, image_name + ".pdf"))
        fig.savefig(os.path.join(self.plots_dir, image_name + ".png"))

        if add_tensorboard:
            self.logger.experiment.add_figure(f"Accuracy over residual blocks", fig)

        df = pd.DataFrame({
            "accuracy_train": accuracy_trajectory_train,
            "accuracy_val": accuracy_trajectory_val
        })
        df.index.name = "layers"
        df.to_csv(os.path.join(self.plots_dir, image_name + ".csv"))

        plt.close(fig)

    def _plot_loss_over_layers(self, datamodule, color_background=True, add_tensorboard=False, loss_type=None):
        loss_trajectory_train = self._calcualte_loss_trajectory(datamodule.train_dataloader(), loss_type=loss_type)
        loss_trajectory_val = self._calcualte_loss_trajectory(datamodule.val_dataloader(), loss_type=loss_type)

        for plot_type in ["linear", "logarithmic"]:
            fig, axs = plt.subplots()

            if plot_type == "linear":
                axs.plot(loss_trajectory_train, label='Train')
                axs.plot(loss_trajectory_val, label='Test')
            elif plot_type == "logarithmic":
                axs.semilogy(loss_trajectory_train, label='Train')
                axs.semilogy(loss_trajectory_val, label='Test')
            
            
            if color_background:
                self._color_background_residual_stages(axs, self.model.num_blocks)
            
            axs.set_xlabel("$k$ (residual block)")
            axs.set_ylabel(r'$\mathcal{L}_{\mathrm{CE}}(x)$')
            axs.legend()
            axs.grid()
            axs.xaxis.set_major_locator(MaxNLocator(integer=True))
            if len(loss_trajectory_train) > 1:
                axs.set_xlim(0, len(loss_trajectory_train) - 1)

            fig.tight_layout()
            image_name = f"loss_trajectory_{self.current_epoch}_{plot_type}" + ("_blocks_background" if color_background else "") + (f"_{loss_type}" if loss_type is not None else "")
            fig.savefig(os.path.join(self.plots_dir, image_name + ".pdf"))
            fig.savefig(os.path.join(self.plots_dir, image_name + ".png"))
            
            if add_tensorboard:
                self.logger.experiment.add_figure(f"Loss over blocks {plot_type}", fig)
            plt.close(fig)

        df = pd.DataFrame({
            "loss_train": loss_trajectory_train,
            "loss_val": loss_trajectory_val
        })
        df.index.name = "layers"
        df.to_csv(os.path.join(self.plots_dir, image_name + ".csv"))

    def _calcualte_loss_trajectory(self, dataloader, loss_type=None):
        if loss_type is None:
            loss_type = "cross_entropy"
        loss_trajectory_sum = None
        total_samples = 0
        
        if loss_type == "cross_entropy":
            loss_fcn = F.cross_entropy
        elif loss_type == "cropped_cross_entropy":
                def loss_fcn(y_hat, y, reduction="mean"):
                    delta = torch.log(torch.tensor(2.0))
                    loss_per_sample = F.cross_entropy(y_hat, y, reduction="none")
                    loss_tilde = torch.clamp(loss_per_sample - delta, min=0.0)

                    if reduction == "mean":
                        return loss_tilde.mean()
                    elif reduction == "sum":
                        return loss_tilde.sum()
                    elif reduction == "none":
                        return loss_tilde
                    else:
                        raise ValueError(f"Unknown reduction: {reduction}")
        elif loss_type == "double_cropped_cross_entropy":
                def loss_fcn(y_hat, y, reduction="mean"):
                    delta = torch.log(torch.tensor(2.0)) / 2
                    loss_per_sample = F.cross_entropy(y_hat, y, reduction="none")
                    max = torch.log(torch.tensor(10.0))
                    loss_tilde = torch.clamp(loss_per_sample - delta, min=0.0, max=max)

                    if reduction == "mean":
                        return loss_tilde.mean()
                    elif reduction == "sum":
                        return loss_tilde.sum()
                    elif reduction == "none":
                        return loss_tilde
                    else:
                        raise ValueError(f"Unknown reduction: {reduction}")
                
        self.model.eval()
        # Iterate over the batches
        for x, y in dataloader:
            total_samples += y.size(0)

            x = x.to(self.model.device)
            y = y.to(self.model.device)
            
            # loss trajectory of current batch
            with torch.no_grad():
                y_hat_trajectory = self.model.forward_trajectory(x)
                loss_trajectory_batch = [loss_fcn(y_hat, y, reduction='sum').to("cpu").detach().numpy() for y_hat in y_hat_trajectory]

            if loss_trajectory_sum is None:
                loss_trajectory_sum = np.array(loss_trajectory_batch)
            else:
                loss_trajectory_sum += np.array(loss_trajectory_batch)

        loss_trajectory = loss_trajectory_sum / total_samples
        self.model.train()
        return loss_trajectory
    
    def _calcualte_accuracy_trajectory(self, dataloader):
        accuracy_trajectory_sum = None
        total_samples = 0

        self.model.eval()
        # Iterate over the batches
        for x, y in dataloader:
            total_samples += y.size(0)

            x = x.to(self.model.device)
            y = y.to(self.model.device)

            # accuracy trajectory of current batch
            with torch.no_grad():
                y_hat_trajectory = self.model.forward_trajectory(x)
                # Get predicted class (max probability) for each output in the trajectory
                accuracy_trajectory_batch = [torch.argmax(y_hat, dim=1) == y for y_hat in y_hat_trajectory]
                
                # Convert boolean to integers (True=1, False=0) and compute sum of correct predictions
                accuracy_trajectory_batch = [acc.float().sum().to("cpu").detach().numpy() for acc in accuracy_trajectory_batch]

            if accuracy_trajectory_sum is None:
                accuracy_trajectory_sum = np.array(accuracy_trajectory_batch)
            else:
                accuracy_trajectory_sum += np.array(accuracy_trajectory_batch)

        accuracy_trajectory = accuracy_trajectory_sum / total_samples
        self.model.train()
        return accuracy_trajectory

    def _calculate_entropy_trajectory(self, dataloader):
        """
        Calculate the entropy trajectory over layers without early exit decisions.
        Returns the average entropy at each layer for the given dataloader.
        """
        entropy_trajectory_sum = None
        total_samples = 0

        self.model.eval()
        # Iterate over the batches
        for x, y in dataloader:
            total_samples += y.size(0)

            x = x.to(self.model.device)
            y = y.to(self.model.device)

            # entropy trajectory of current batch
            with torch.no_grad():
                y_hat_trajectory = self.model.forward_trajectory(x)
                
                def entropy(y_hat):
                    softmax_p = F.softmax(y_hat, dim=1)
                    # Calculate the entropy of the output (avoid log(0) with small epsilon)
                    entropy = -torch.sum(softmax_p * torch.log(softmax_p + 1e-8), dim=1)
                    return entropy

                # Calculate entropy per sample for each layer
                entropy_trajectory_batch = [
                    entropy(y_hat).sum().to("cpu").detach().numpy()
                    for y_hat in y_hat_trajectory
                ]

            if entropy_trajectory_sum is None:
                entropy_trajectory_sum = np.array(entropy_trajectory_batch)
            else:
                entropy_trajectory_sum += np.array(entropy_trajectory_batch)

        entropy_trajectory = entropy_trajectory_sum / total_samples
        self.model.train()
        return entropy_trajectory

    def _plot_entropy_over_layers(self, datamodule, color_background=True, add_tensorboard=False):
        """
        Plot entropy trajectory over layers without early exit decisions.
        Similar to loss and accuracy plotting but for entropy.
        """
        entropy_trajectory_train = self._calculate_entropy_trajectory(datamodule.train_dataloader())
        entropy_trajectory_val = self._calculate_entropy_trajectory(datamodule.val_dataloader())

        for plot_type in ["linear", "logarithmic"]:
            fig, axs = plt.subplots()

            if plot_type == "linear":
                axs.plot(entropy_trajectory_train, label='Train')
                axs.plot(entropy_trajectory_val, label='Test')
            elif plot_type == "logarithmic":
                axs.semilogy(entropy_trajectory_train, label='Train')
                axs.semilogy(entropy_trajectory_val, label='Test')
            
            if color_background:
                self._color_background_residual_stages(axs, self.model.num_blocks)
            
            axs.set_xlabel("$k$ (residual block index)")
            axs.set_ylabel(r'$\mathcal{H}(\hat{y}_k)$')
            axs.legend()
            axs.grid()
            axs.xaxis.set_major_locator(MaxNLocator(integer=True))
            if len(entropy_trajectory_train) > 1:
                axs.set_xlim(0, len(entropy_trajectory_train) - 1)

            fig.tight_layout()
            image_name = f"entropy_trajectory_{self.current_epoch}_{plot_type}" + ("_blocks_background" if color_background else "")
            fig.savefig(os.path.join(self.plots_dir, image_name + ".pdf"))
            fig.savefig(os.path.join(self.plots_dir, image_name + ".png"))
            
            if add_tensorboard:
                self.logger.experiment.add_figure(f"Entropy over blocks {plot_type}", fig)
            plt.close(fig)

        # Save data to CSV
        df = pd.DataFrame({
            "entropy_train": entropy_trajectory_train,
            "entropy_val": entropy_trajectory_val
        })
        df.index.name = "layers"
        df.to_csv(os.path.join(self.plots_dir, f"entropy_trajectory_{self.current_epoch}.csv"))

    def _color_background_residual_stages(self, axs, num_blocks, parameters=False):
            # color the different stages in distinct colors
            num_blocks = self.model.num_blocks
            colors = [
                (237, 205, 255),  # Pink
                (187, 232, 164),  # Green
                (255, 217, 193),  # Orange
                (199, 227, 243),  # Blue
                (255, 128, 128),  # Light Red
                (128, 255, 128),  # Light Green
                (128, 128, 255),  # Light Blue
                (255, 255, 128),  # Light Yellow
                (255, 153, 204),  # Light Pink
                (153, 204, 255),  # Light Sky Blue
            ]

            # Determine the x boundaries for each stage
            if parameters:
                # parameters = N
                x_boundaries = [0] + [sum(num_blocks[:i+1])-1 for i in range(len(num_blocks))]
            else:
                # ouputs = N + 1
                x_boundaries = [0] + [sum(num_blocks[:i+1]) for i in range(len(num_blocks))]
            

            for i, _ in enumerate(num_blocks):
                color_float = tuple(c/255 for c in colors[i % len(colors)])
                axs.axvspan(
                    x_boundaries[i], x_boundaries[i + 1], 
                    facecolor=color_float, 
                    alpha=0.3
                )

    def _calculate_loss_trajectory_early_exits(self, dataloader, classify_intermediate=True):
        loss_sum_true = None
        loss_sum_false = None
        loss_sq_sum_true = None
        loss_sq_sum_false = None
        total_samples_true = None
        total_samples_false = None

        self.model.eval()
        for x, y in dataloader:
            x = x.to(self.model.device)
            y = y.to(self.model.device)

            with torch.no_grad():
                y_hat_trajectory = self.model.forward_trajectory(x)
                y_hat_final = self.model.forward(x)

                # Assert that the last output of forward_trajectory matches the output of forward
                assert torch.allclose(y_hat_trajectory[-1], y_hat_final, atol=1e-6), \
                    "The final output of forward_trajectory does not match the output of forward"

                loss_per_sample = [
                    F.cross_entropy(y_hat, y, reduction='none').cpu().detach()
                    for y_hat in y_hat_trajectory
                ]

                # Determine which samples are correctly classified either at the intermediate layers or only at the final layer
                if classify_intermediate:
                    correct_trajectory = [(torch.argmax(y_hat, dim=1) == y).cpu() for y_hat in y_hat_trajectory]
                else:
                    correct_final = (torch.argmax(y_hat_final, dim=1) == y).cpu()
                    correct_trajectory = [correct_final] * len(loss_per_sample)


                loss_true_batch = []
                loss_false_batch = []
                loss_sq_true_batch = []
                loss_sq_false_batch = []
                samples_true_batch = []
                samples_false_batch = []

                for i in range(len(loss_per_sample)):
                    correct_mask = correct_trajectory[i]
                    true_losses = loss_per_sample[i][correct_mask]
                    false_losses = loss_per_sample[i][~correct_mask]

                    loss_true_batch.append(true_losses.sum().item())
                    loss_false_batch.append(false_losses.sum().item())
                    loss_sq_true_batch.append((true_losses**2).sum().item())
                    loss_sq_false_batch.append((false_losses**2).sum().item())
                    samples_true_batch.append(correct_mask.sum().item())
                    samples_false_batch.append((~correct_mask).sum().item())

                # convert to numpy arrays
                loss_true_batch = np.array(loss_true_batch)
                loss_false_batch = np.array(loss_false_batch)
                loss_sq_true_batch = np.array(loss_sq_true_batch)
                loss_sq_false_batch = np.array(loss_sq_false_batch)
                samples_true_batch = np.array(samples_true_batch)
                samples_false_batch = np.array(samples_false_batch)

            # accumulate
            if loss_sum_true is None:
                loss_sum_true = loss_true_batch
                loss_sum_false = loss_false_batch
                loss_sq_sum_true = loss_sq_true_batch
                loss_sq_sum_false = loss_sq_false_batch
                total_samples_true = samples_true_batch
                total_samples_false = samples_false_batch
            else:
                loss_sum_true += loss_true_batch
                loss_sum_false += loss_false_batch
                loss_sq_sum_true += loss_sq_true_batch
                loss_sq_sum_false += loss_sq_false_batch
                total_samples_true += samples_true_batch
                total_samples_false += samples_false_batch

        # means
        loss_trajectory_true = np.divide(loss_sum_true, total_samples_true,
                                        out=np.zeros_like(loss_sum_true),
                                        where=total_samples_true != 0)
        loss_trajectory_false = np.divide(loss_sum_false, total_samples_false,
                                        out=np.zeros_like(loss_sum_false),
                                        where=total_samples_false != 0)

        # variances
        var_true = np.divide(loss_sq_sum_true, total_samples_true,
                            out=np.zeros_like(loss_sq_sum_true),
                            where=total_samples_true != 0) - loss_trajectory_true**2
        var_false = np.divide(loss_sq_sum_false, total_samples_false,
                            out=np.zeros_like(loss_sq_sum_false),
                            where=total_samples_false != 0) - loss_trajectory_false**2

        # standard deviations
        std_trajectory_true = np.sqrt(np.maximum(var_true, 0))
        std_trajectory_false = np.sqrt(np.maximum(var_false, 0))

        self.model.train()
        return loss_trajectory_true, loss_trajectory_false, std_trajectory_true, std_trajectory_false

    def _calculate_entropy_trajectory_early_exits(self, dataloader, classify_intermediate=True):
        entropy_sum_true = None
        entropy_sum_false = None
        entropy_sq_sum_true = None
        entropy_sq_sum_false = None
        total_samples_true = None
        total_samples_false = None

        self.model.eval()
        # Iterate over the batches
        for x, y in dataloader:
            x = x.to(self.model.device)
            y = y.to(self.model.device)

            # entropy trajectory of current batch
            with torch.no_grad():
                y_hat_trajectory = self.model.forward_trajectory(x)
                y_hat_final = self.model.forward(x)

                # Assert that the last output of forward_trajectory matches the output of forward
                assert torch.allclose(y_hat_trajectory[-1], y_hat_final, atol=1e-6), \
                    "The final output of forward_trajectory does not match the output of forward"
                
                def entropy(y_hat):
                    softmax_p = F.softmax(y_hat, dim=1)
                    # Calculate the entropy of the output
                    entropy = -torch.sum(softmax_p * torch.log(softmax_p), dim=1)
                    return entropy

                # Calculate entropy per sample for each layer
                entropy_per_sample = [
                    entropy(y_hat).to("cpu").detach()
                    for y_hat in y_hat_trajectory
                ]
                

                # Determine which samples are correctly classified either at the intermediate layers or only at the final layer
                if classify_intermediate:
                    correct_trajectory = [(torch.argmax(y_hat, dim=1) == y).cpu() for y_hat in y_hat_trajectory]
                else:
                    correct_final = (torch.argmax(y_hat_final, dim=1) == y).cpu()
                    correct_trajectory = [correct_final] * len(entropy_per_sample)

                
                # Split samples into correctly and incorrectly classified per layer
                entropy_true_batch = []
                entropy_false_batch = []
                entropy_sq_true_batch = []
                entropy_sq_false_batch = []
                samples_true_batch = []
                samples_false_batch = []
                
                for i in range(len(entropy_per_sample)):
                    correct_mask = correct_trajectory[i]
                    true_entropies = entropy_per_sample[i][correct_mask]
                    false_entropies = entropy_per_sample[i][~correct_mask]

                    entropy_true_batch.append(true_entropies.sum().item())
                    entropy_false_batch.append(false_entropies.sum().item())
                    entropy_sq_true_batch.append((true_entropies**2).sum().item())
                    entropy_sq_false_batch.append((false_entropies**2).sum().item())
                    samples_true_batch.append(correct_mask.sum().item())
                    samples_false_batch.append((~correct_mask).sum().item())
                
                entropy_true_batch = np.array(entropy_true_batch)
                entropy_false_batch = np.array(entropy_false_batch)
                entropy_sq_true_batch = np.array(entropy_sq_true_batch)
                entropy_sq_false_batch = np.array(entropy_sq_false_batch)
                samples_true_batch = np.array(samples_true_batch)
                samples_false_batch = np.array(samples_false_batch)

            # Accumulate sums
            if entropy_sum_true is None:
                entropy_sum_true = entropy_true_batch
                entropy_sum_false = entropy_false_batch
                entropy_sq_sum_true = entropy_sq_true_batch
                entropy_sq_sum_false = entropy_sq_false_batch
                total_samples_true = samples_true_batch
                total_samples_false = samples_false_batch
            else:
                entropy_sum_true += entropy_true_batch
                entropy_sum_false += entropy_false_batch
                entropy_sq_sum_true += entropy_sq_true_batch
                entropy_sq_sum_false += entropy_sq_false_batch
                total_samples_true += samples_true_batch
                total_samples_false += samples_false_batch

        # Calculate averages per layer
        entropy_trajectory_true = np.divide(entropy_sum_true, total_samples_true, 
                                       out=np.zeros_like(entropy_sum_true), 
                                       where=total_samples_true!=0)
        entropy_trajectory_false = np.divide(entropy_sum_false, total_samples_false,
                                        out=np.zeros_like(entropy_sum_false), 
                                        where=total_samples_false!=0)

        # variances
        var_true = np.divide(entropy_sq_sum_true, total_samples_true,
                            out=np.zeros_like(entropy_sq_sum_true),
                            where=total_samples_true != 0) - entropy_trajectory_true**2
        var_false = np.divide(entropy_sq_sum_false, total_samples_false,
                            out=np.zeros_like(entropy_sq_sum_false),
                            where=total_samples_false != 0) - entropy_trajectory_false**2

        # standard deviations
        std_trajectory_true = np.sqrt(np.maximum(var_true, 0))
        std_trajectory_false = np.sqrt(np.maximum(var_false, 0))
        
        self.model.train()
        return entropy_trajectory_true, entropy_trajectory_false, std_trajectory_true, std_trajectory_false
    
    def _calculate_final_prediction_l1_distance_early_exits(self, dataloader, classify_intermediate=True):
        """
        Calculate the L1 distance between the final output and intermediate outputs.
        Computes softmax probability distances:
        - Softmax: ||F(y_hat_final) - F(y_hat_i)||_1, where F = softmax
        
        Returns:
            (
                softmax_distance_all,
                softmax_std_all,
                softmax_distance_true,
                softmax_distance_false,
                softmax_std_true,
                softmax_std_false,
            )
        """
        # For softmax
        softmax_sum_all = None
        softmax_sq_sum_all = None
        softmax_sum_true = None
        softmax_sum_false = None
        softmax_sq_sum_true = None
        softmax_sq_sum_false = None
        
        total_samples_all = None
        total_samples_true = None
        total_samples_false = None

        self.model.eval()
        # Iterate over the batches
        for x, y in dataloader:
            x = x.to(self.model.device)
            y = y.to(self.model.device)

            # L1 distance trajectory of current batch
            with torch.no_grad():
                y_hat_trajectory = self.model.forward_trajectory(x)
                y_hat_final = self.model.forward(x)

                # Assert that the last output of forward_trajectory matches the output of forward
                assert torch.allclose(y_hat_trajectory[-1], y_hat_final, atol=1e-6), \
                    "The final output of forward_trajectory does not match the output of forward"
                
                # Get softmax probabilities
                f_final = F.softmax(y_hat_final, dim=1)
                f_trajectory = [F.softmax(y_hat_i, dim=1) for y_hat_i in y_hat_trajectory]
                
                # Determine which samples are correctly classified at the final layer
                final_predictions = torch.argmax(y_hat_final, dim=1)
                correct_mask = (final_predictions == y).cpu()
                
                # Compute L1 distances for softmax per sample for each layer
                softmax_distance_per_sample = []
                
                for i, y_hat_i in enumerate(y_hat_trajectory[:-1]):  # All layers except final
                    # Softmax L1 distance: ||F(y_hat_final) - F(y_hat_i)||_1
                    softmax_l1 = torch.sum(torch.abs(f_final - f_trajectory[i]), dim=1).cpu().detach()
                    softmax_distance_per_sample.append(softmax_l1)
                
                # Split samples into correctly and incorrectly classified
                softmax_all_batch = []
                softmax_true_batch = []
                softmax_false_batch = []
                softmax_sq_all_batch = []
                softmax_sq_true_batch = []
                softmax_sq_false_batch = []
                
                samples_all_batch = []
                samples_true_batch = []
                samples_false_batch = []
                
                for i in range(len(softmax_distance_per_sample)):
                    # Softmax
                    softmax_all = softmax_distance_per_sample[i]
                    softmax_true = softmax_distance_per_sample[i][correct_mask]
                    softmax_false = softmax_distance_per_sample[i][~correct_mask]

                    softmax_all_batch.append(softmax_all.sum().item())
                    softmax_true_batch.append(softmax_true.sum().item())
                    softmax_false_batch.append(softmax_false.sum().item())
                    softmax_sq_all_batch.append((softmax_all**2).sum().item())
                    softmax_sq_true_batch.append((softmax_true**2).sum().item())
                    softmax_sq_false_batch.append((softmax_false**2).sum().item())
                    
                    samples_all_batch.append(softmax_all.numel())
                    samples_true_batch.append(correct_mask.sum().item())
                    samples_false_batch.append((~correct_mask).sum().item())
                
                softmax_all_batch = np.array(softmax_all_batch)
                softmax_true_batch = np.array(softmax_true_batch)
                softmax_false_batch = np.array(softmax_false_batch)
                softmax_sq_all_batch = np.array(softmax_sq_all_batch)
                softmax_sq_true_batch = np.array(softmax_sq_true_batch)
                softmax_sq_false_batch = np.array(softmax_sq_false_batch)
                
                samples_all_batch = np.array(samples_all_batch)
                samples_true_batch = np.array(samples_true_batch)
                samples_false_batch = np.array(samples_false_batch)

            # Accumulate sums
            if softmax_sum_true is None:
                softmax_sum_all = softmax_all_batch
                softmax_sum_true = softmax_true_batch
                softmax_sum_false = softmax_false_batch
                softmax_sq_sum_all = softmax_sq_all_batch
                softmax_sq_sum_true = softmax_sq_true_batch
                softmax_sq_sum_false = softmax_sq_false_batch
                
                total_samples_all = samples_all_batch
                total_samples_true = samples_true_batch
                total_samples_false = samples_false_batch
            else:
                softmax_sum_all += softmax_all_batch
                softmax_sum_true += softmax_true_batch
                softmax_sum_false += softmax_false_batch
                softmax_sq_sum_all += softmax_sq_all_batch
                softmax_sq_sum_true += softmax_sq_true_batch
                softmax_sq_sum_false += softmax_sq_false_batch
                
                total_samples_all += samples_all_batch
                total_samples_true += samples_true_batch
                total_samples_false += samples_false_batch

        # Calculate averages per layer
        softmax_distance_all = np.divide(softmax_sum_all, total_samples_all,
                                         out=np.zeros_like(softmax_sum_all),
                                         where=total_samples_all!=0)
        softmax_distance_true = np.divide(softmax_sum_true, total_samples_true, 
                                         out=np.zeros_like(softmax_sum_true), 
                                         where=total_samples_true!=0)
        softmax_distance_false = np.divide(softmax_sum_false, total_samples_false,
                                          out=np.zeros_like(softmax_sum_false), 
                                          where=total_samples_false!=0)

        # Softmax variances
        softmax_var_all = np.divide(softmax_sq_sum_all, total_samples_all,
                                   out=np.zeros_like(softmax_sq_sum_all),
                                   where=total_samples_all != 0) - softmax_distance_all**2
        softmax_var_true = np.divide(softmax_sq_sum_true, total_samples_true,
                                    out=np.zeros_like(softmax_sq_sum_true),
                                    where=total_samples_true != 0) - softmax_distance_true**2
        softmax_var_false = np.divide(softmax_sq_sum_false, total_samples_false,
                                     out=np.zeros_like(softmax_sq_sum_false),
                                     where=total_samples_false != 0) - softmax_distance_false**2

        # Softmax standard deviations
        softmax_std_all = np.sqrt(np.maximum(softmax_var_all, 0))
        softmax_std_true = np.sqrt(np.maximum(softmax_var_true, 0))
        softmax_std_false = np.sqrt(np.maximum(softmax_var_false, 0))
        
        self.model.train()
        return (
            softmax_distance_all,
            softmax_std_all,
            softmax_distance_true,
            softmax_distance_false,
            softmax_std_true,
            softmax_std_false,
        )

    def _plot_final_prediction_l1_distance_over_layers(self, datamodule, color_background=True, add_tensorboard=False):
        """
        Plot L1 distance between final and intermediate outputs over layers.
        Plots softmax probability distance:
        - Softmax: Di(x) = ||F(y_hat_final(x)) - F(y_hat_i(x))||_1, where F = softmax
        """
        # Compute L1 distances per layer for train/val
        softmax_train_all, softmax_std_train_all, softmax_train_correct, softmax_train_false, softmax_std_train_correct, softmax_std_train_false = \
            self._calculate_final_prediction_l1_distance_early_exits(datamodule.train_dataloader())
        
        softmax_val_all, softmax_std_val_all, softmax_val_correct, softmax_val_false, softmax_std_val_correct, softmax_std_val_false = \
            self._calculate_final_prediction_l1_distance_early_exits(datamodule.val_dataloader())

        # Plot softmax L1 distance
        for plot_type in ["linear", "logarithmic"]:
            zoom_width = 1.1
            fig, axs = plt.subplots(figsize=(6.4*zoom_width, 4.8 * 0.75))

            if plot_type == "linear":
                axs.plot(softmax_train_all, label='Train', color='black')
                axs.fill_between(range(len(softmax_train_all)),
                               softmax_train_all - softmax_std_train_all,
                               softmax_train_all + softmax_std_train_all, alpha=0.2, color='black')

                axs.plot(softmax_val_correct, label='Test Correct', color='darkblue', linestyle='--')
                axs.fill_between(range(len(softmax_val_correct)), 
                               softmax_val_correct - softmax_std_val_correct,
                               softmax_val_correct + softmax_std_val_correct, alpha=0.2, color='darkblue')
                
                axs.plot(softmax_val_false, label='Test False', color='darkorange', linestyle='--')
                axs.fill_between(range(len(softmax_val_false)), 
                               softmax_val_false - softmax_std_val_false,
                               softmax_val_false + softmax_std_val_false, alpha=0.2, color='darkorange')

            elif plot_type == "logarithmic":
                axs.semilogy(softmax_train_all, label='Train', color='black')
                axs.semilogy(softmax_val_correct, label='Test Correct', color='tab:blue', linestyle='--')
                axs.semilogy(softmax_val_false, label='Test False', color='tab:red', linestyle='--')

            if color_background:
                self._color_background_residual_stages(axs, self.model.num_blocks)

            axs.set_xlabel("$k$ (residual block index)")
            axs.set_ylabel(r"$D_i(x) = ||F_{final}(x) - F_i(x)||_1$")
            axs.legend()
            axs.grid()
            axs.xaxis.set_major_locator(MaxNLocator(integer=True))
            if len(softmax_train_correct) > 1:
                axs.set_xlim(0, len(softmax_train_correct) - 1)

            fig.tight_layout()
            image_name = f"l1_distance_trajectory_{self.current_epoch}_{plot_type}" + ("_blocks_background" if color_background else "")
            fig.savefig(os.path.join(self.plots_dir, image_name + ".pdf"))
            fig.savefig(os.path.join(self.plots_dir, image_name + ".png"), dpi=600)

            if add_tensorboard:
                self.logger.experiment.add_figure(f"L1 Distance over blocks {plot_type}", fig)
            plt.close(fig)

        # Save data to CSV
        df = pd.DataFrame({
            "l1_distance_train_all": softmax_train_all,
            "std_train_all": softmax_std_train_all,
            "l1_distance_train_correct": softmax_train_correct,
            "l1_distance_train_false": softmax_train_false,
            "std_train_correct": softmax_std_train_correct,
            "std_train_false": softmax_std_train_false,
            "l1_distance_val_all": softmax_val_all,
            "std_val_all": softmax_std_val_all,
            "l1_distance_val_correct": softmax_val_correct,
            "l1_distance_val_false": softmax_val_false,
            "std_val_correct": softmax_std_val_correct,
            "std_val_false": softmax_std_val_false,
        })
        df.index.name = "layers"
        df.to_csv(os.path.join(self.plots_dir, f"l1_distance_trajectory_{self.current_epoch}.csv"))
    
    def _plot_loss_over_layers_early_exits(self, datamodule, include_std=False, color_background=True, add_tensorboard=False, classify_intermediate=True):
        loss_trajectory_train_correct, loss_trajectory_train_false, loss_std_train, loss_std_train_false = self._calculate_loss_trajectory_early_exits(datamodule.train_dataloader(), classify_intermediate=classify_intermediate)
        loss_trajectory_val_correct, loss_trajectory_val_false, loss_std_val, loss_std_val_false = self._calculate_loss_trajectory_early_exits(datamodule.val_dataloader(), classify_intermediate=classify_intermediate)
        loss_trajectory_train = self._calcualte_loss_trajectory(datamodule.train_dataloader())
        loss_trajectory_val = self._calcualte_loss_trajectory(datamodule.val_dataloader())

        print(f"Loss trajectory correct vs incorrect")

        for plot_type in ["linear", "logarithmic"]:
            fig, axs = plt.subplots()

            axs.plot(loss_trajectory_train_correct, '-', color='green', label='Train Correct')
            axs.plot(loss_trajectory_val_correct, '--', color='green', label='Test Correct')
            axs.plot(loss_trajectory_train, '-.', color='blue', label='Train All')
            axs.plot(loss_trajectory_train_false, '-', color='red', label='Train False')
            axs.plot(loss_trajectory_val_false, '--', color='red', label='Test False')
            axs.plot(loss_trajectory_val, '-.', color='blue', label='Test All')

            if include_std:
                # Train Correct ±STD (solid → dotted)
                axs.plot(
                    loss_trajectory_train_correct + loss_std_train,
                    linestyle=':', color='green', label='Train Correct Std'
                )
                axs.plot(
                    loss_trajectory_train_correct - loss_std_train,
                    linestyle=':', color='green'
                )

                # Test Correct ±STD (dashed → dash-dot)
                axs.plot(
                    loss_trajectory_val_correct + loss_std_val,
                    linestyle='-.', color='green', label='Test Correct Std'
                )
                axs.plot(
                    loss_trajectory_val_correct - loss_std_val,
                    linestyle='-.', color='green'
                )

                # Train False ±STD (solid → dotted)
                axs.plot(
                    loss_trajectory_train_false + loss_std_train_false,
                    linestyle=':', color='red', label='Train False Std'
                )
                axs.plot(
                    loss_trajectory_train_false - loss_std_train_false,
                    linestyle=':', color='red'
                )

                # Test False ±STD (dashed → dash-dot)
                axs.plot(
                    loss_trajectory_val_false + loss_std_val_false,
                    linestyle='-.', color='red', label='Test False Std'
                )
                axs.plot(
                    loss_trajectory_val_false - loss_std_val_false,
                    linestyle='-.', color='red'
                )

            # Set y-scale
            axs.set_yscale("linear" if plot_type == "linear" else "log")

            if color_background:
                self._color_background_residual_stages(axs, self.model.num_blocks)
            
            axs.set_xlabel("$k$ (residual block)")
            axs.set_ylabel(r'$\mathcal{L}_{\mathrm{CE}}(\hat{\mathbf{y}}_{k})$')
            axs.legend()
            axs.grid()
            axs.xaxis.set_major_locator(MaxNLocator(integer=True))
            if len(loss_trajectory_train_correct) > 1:
                axs.set_xlim(0, len(loss_trajectory_train_correct) - 1)

            fig.tight_layout()
            image_name = f"loss_trajectory_early_exits_{self.current_epoch}_{plot_type}" + ("_blocks_background" if color_background else "") + ("_with_std" if include_std else "") + ("_classify_intermediate" if classify_intermediate else "")
            print(f"Save loss trajectory early exits {os.path.join(self.plots_dir, image_name + '.pdf')}")
            fig.savefig(os.path.join(self.plots_dir, image_name + ".pdf"))
            fig.savefig(os.path.join(self.plots_dir, image_name + ".png"))
            
            if add_tensorboard:
                self.logger.experiment.add_figure(f"Loss Trajectory Early Exits ({plot_type})" + "with STD" if include_std else "" + ("_classify_intermediate" if classify_intermediate else ""), fig)
            plt.close(fig)

        df = pd.DataFrame({
            "loss_trajectory_train": loss_trajectory_train_correct,
            "loss_trajectory_val": loss_trajectory_val_correct,
            "loss_trajectory_train_false": loss_trajectory_train_false,
            "loss_trajectory_val_false": loss_trajectory_val_false,
            "loss_std_train": loss_std_train,
            "loss_std_val": loss_std_val,
            "loss_std_train_false": loss_std_train_false,
            "loss_std_val_false": loss_std_val_false
        })
        df.index.name = "layers"
        df.to_csv(os.path.join(self.plots_dir, f"loss_trajectory_early_exits_{self.current_epoch}_{'classify_intermediate' if classify_intermediate else ''}.csv"))
        print(f"Save loss trajectory early exits {os.path.join(self.plots_dir, f'loss_trajectory_early_exits_{self.current_epoch}_{'classify_intermediate' if classify_intermediate else 'classify_final'}.csv')}")

    def _plot_entropy_over_layers_early_exits(self, datamodule, include_std=False, color_background=True, add_tensorboard=False, classify_intermediate=True):
        entropy_trajectory_train_correct, entropy_trajectory_train_false, entropy_trajectory_std_train_correct, entropy_trajectory_std_train_false = self._calculate_entropy_trajectory_early_exits(datamodule.train_dataloader(), classify_intermediate=classify_intermediate)
        entropy_trajectory_val_correct, entropy_trajectory_val_false, entropy_trajectory_std_val_correct, entropy_trajectory_std_val_false = self._calculate_entropy_trajectory_early_exits(datamodule.val_dataloader(), classify_intermediate=classify_intermediate)
        entropy_trajectory_train = self._calculate_entropy_trajectory(datamodule.train_dataloader())
        entropy_trajectory_val = self._calculate_entropy_trajectory(datamodule.val_dataloader())

        print(f"Entropy trajectory correct vs incorrect")

        for plot_type in ["linear", "logarithmic"]:
            fig, axs = plt.subplots()

            axs.plot(entropy_trajectory_train_correct, '-', color='green', label='Train Correct')
            axs.plot(entropy_trajectory_val_correct, '--', color='green', label='Test Correct')
            axs.plot(entropy_trajectory_train, '-.', color='blue', label='Train All')
            axs.plot(entropy_trajectory_train_false, '-', color='red', label='Train False')
            axs.plot(entropy_trajectory_val_false, '--', color='red', label='Test False')
            axs.plot(entropy_trajectory_val, '-.', color='blue', label='Test All')

            if include_std:
                # Train Correct ±STD (solid → dotted)
                axs.plot(
                    entropy_trajectory_train_correct + entropy_trajectory_std_train_correct,
                    linestyle=':', color='green', label='Train Correct Std'
                )
                axs.plot(
                    entropy_trajectory_train_correct - entropy_trajectory_std_train_correct,
                    linestyle=':', color='green'
                )

                # Test Correct ±STD (dashed → dash-dot)
                axs.plot(
                    entropy_trajectory_val_correct + entropy_trajectory_std_val_correct,
                    linestyle='-.', color='green', label='Test Correct Std'
                )
                axs.plot(
                    entropy_trajectory_val_correct - entropy_trajectory_std_val_correct,
                    linestyle='-.', color='green'
                )

                # Train False ±STD (solid → dotted)
                axs.plot(
                    entropy_trajectory_train_false + entropy_trajectory_std_train_false,
                    linestyle=':', color='red', label='Train False Std'
                )
                axs.plot(
                    entropy_trajectory_train_false - entropy_trajectory_std_train_false,
                    linestyle=':', color='red'
                )

                # Test False ±STD (dashed → dash-dot)
                axs.plot(
                    entropy_trajectory_val_false + entropy_trajectory_std_val_false,
                    linestyle='-.', color='red', label='Test False Std'
                )
                axs.plot(
                    entropy_trajectory_val_false - entropy_trajectory_std_val_false,
                    linestyle='-.', color='red'
                )

            # Set y-scale
            axs.set_yscale("linear" if plot_type == "linear" else "log")

            if color_background:
                self._color_background_residual_stages(axs, self.model.num_blocks)
            
            axs.set_xlabel("$k$ (residual block index)")
            axs.set_ylabel(r'$\mathcal{H}(\hat{\mathbf{y}}_{k})$')
            axs.legend()
            axs.grid()
            axs.xaxis.set_major_locator(MaxNLocator(integer=True))
            if len(entropy_trajectory_train_correct) > 1:
                axs.set_xlim(0, len(entropy_trajectory_train_correct) - 1)

            fig.tight_layout()
            image_name = f"entropy_trajectory_early_exits_{self.current_epoch}_{plot_type}" + ("_blocks_background" if color_background else "") + ("_with_std" if include_std else "") + ("_classify_intermediate" if classify_intermediate else "")
            print(f"Save entropy trajectory early exits {os.path.join(self.plots_dir, image_name + '.pdf')}")
            fig.savefig(os.path.join(self.plots_dir, image_name + ".pdf"))
            fig.savefig(os.path.join(self.plots_dir, image_name + ".png"))
            
            if add_tensorboard:
                self.logger.experiment.add_figure(f"Entropy Trajectory Early Exits ({plot_type})" + ("_with_std" if include_std else "") + ("_classify_intermediate" if classify_intermediate else ""), fig)
            plt.close(fig)

        df = pd.DataFrame({
            "entropy_trajectory_train": entropy_trajectory_train_correct,
            "entropy_trajectory_val": entropy_trajectory_val_correct,
            "entropy_trajectory_train_false": entropy_trajectory_train_false,
            "entropy_trajectory_val_false": entropy_trajectory_val_false,
            "entropy_std_train": entropy_trajectory_std_train_correct,
            "entropy_std_val": entropy_trajectory_std_val_correct,
            "entropy_std_train_false": entropy_trajectory_std_train_false,
            "entropy_std_val_false": entropy_trajectory_std_val_false
        })
        df.index.name = "layers"
        df.to_csv(os.path.join(self.plots_dir, f"entropy_trajectory_early_exits_{self.current_epoch}_{'classify_intermediate' if classify_intermediate else ''}.csv"))
        print(f"Save entropy trajectory early exits {os.path.join(self.plots_dir, f'entropy_trajectory_early_exits_{self.current_epoch}_{'classify_intermediate' if classify_intermediate else ''}.csv')}")

def run_experiment(learner_options, 
                   dataset_name="mnist", 
                   nn_type=None, 
                   nn_options={}, 
                   dataset_options={}, 
                   trainer_options={"min_epochs": 1}, 
                   experiment_name="", 
                   tb_save_path="./data/tb_logs", 
                   last=False,
                   evaluate_only=False,
                   time_stamp="",
                   precision="32-true",
                   resume_from_checkpoint=None):
    
    hyperparameter_dict = locals()
    pl.seed_everything(42, workers=True)

    data_module = DataModule(dataset_name, dataset_options)

    if nn_type is None:
        default_networks = {
            "mnist": PreActResNet34Mnist,
            "cifar10": PreActResNetCifar32,
            "cifar100": PreActResNet34Cifar100,
            "tinyimagenet":PreActResNet34TinyImageNet
        }
        net = default_networks[dataset_name]()
    else:
        model_class = getattr(resnet, nn_type, None)
        if model_class is None:
            raise ValueError(f"Unknown nn_type '{nn_type}'. Not found in resnet module.")
        net = model_class(**nn_options)
    
    if "64" in precision:
        net = net.double()

    if evaluate_only:
        time_str = time_stamp
    else:
        time_str = datetime.now().strftime("%d_%m_%Y_%H-%M-%S")

    subdir_str = f"{dataset_name}_{experiment_name}_{time_str}"    
    print(f"Saving into {subdir_str}")
    experiment_dir = os.path.join(tb_save_path,subdir_str)
    print(f"Exp dir {experiment_dir}")
    tb_logger = pl.loggers.TensorBoardLogger(tb_save_path, name=subdir_str)
    csv_logger = pl.loggers.CSVLogger(tb_save_path, name=subdir_str)
    os.makedirs(tb_logger.log_dir, exist_ok=True)

    with open(os.path.join(tb_logger.log_dir,"hyperparameters.json"), "w") as json_file:
        json.dump(hyperparameter_dict, json_file, indent=4)
    tb_logger.log_hyperparams(hyperparameter_dict)

    lr_monitor = pl.callbacks.LearningRateMonitor(logging_interval='epoch')

    best_epoch_checkpoint_callback = pl.callbacks.ModelCheckpoint(
        monitor="val_terminal_accuracy",   # Metric to track
        mode="max",           # "min" for loss, "max" for accuracy
        save_top_k=1,         # Keep only the best model
        save_weights_only=False,    # save not only weights
        filename="best_model-{epoch:02d}-{val_terminal_accuracy:.3f}"
    )

    best_train_loss_epoch_checkpoint_callback = pl.callbacks.ModelCheckpoint(
        monitor="terminal_loss",   # Metric to track
        mode="min",           # "min" for loss, "max" for accuracy
        save_top_k=1,         # Keep only the best model
        save_weights_only=False,    # save not only weights
        filename="best_model_loss-{epoch:02d}-{terminal_loss:.5f}"
    )

    last_epoch_checkpoint_callback = pl.callbacks.ModelCheckpoint(
        monitor=None,
        mode="max",
        save_top_k=1,
        save_weights_only=False,
        filename="last"
    )
    
    learn = Learner(net, **learner_options)

    callbacks = [lr_monitor,
                 best_epoch_checkpoint_callback,
                 last_epoch_checkpoint_callback,
                 best_train_loss_epoch_checkpoint_callback]

    is_slurm = "SLURM_JOB_ID" in os.environ
    enable_progress_bar = not is_slurm

    if not enable_progress_bar:
        callbacks.append(EpochStatusLogger())

    trainer = pl.Trainer(**trainer_options, logger=[tb_logger, csv_logger], callbacks=callbacks, enable_progress_bar=enable_progress_bar, precision=precision)

    if not evaluate_only:
        print("Start Training")
        start = time.perf_counter()
        trainer.fit(learn, data_module, ckpt_path=resume_from_checkpoint)
        end = time.perf_counter()
        print(f"Training duration {end - start}")

    # Pick the checkpoint to evaluate
    checkpoint_directory = os.path.join(experiment_dir, "version_0", "checkpoints")
    if os.path.exists(checkpoint_directory):
        files = os.listdir(checkpoint_directory)
        if len(files) > 0:
            if last:
                turnpike_checkpoint_file = os.path.join(checkpoint_directory, "last.ckpt")
            else:
                turnpike_checkpoint_file = os.path.join(checkpoint_directory, files[0])
        else:
            raise FileNotFoundError(f"No checkpoint found in {checkpoint_directory}")
    else:
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_directory}")

    checkpoint = torch.load(turnpike_checkpoint_file, map_location="cpu", weights_only=False)

    best_epoch = checkpoint["epoch"]
    if not evaluate_only:
        best_val_accuracy = float(best_epoch_checkpoint_callback.best_model_score.item())
        
        trainer.logger.experiment.add_scalar("Best Epoch", best_epoch, 0)
        trainer.logger.experiment.add_scalar("Best Validation Accuracy", best_val_accuracy, 0)

        print(f"Best epoch: {best_epoch}, best val accuracy: {best_val_accuracy}")

    # Evaluate and plot over layers
    learn = Learner.load_from_checkpoint(turnpike_checkpoint_file, model=net, **learner_options)

    # Write the per-layer CSVs of this checkpoint to plots_best/
    plots_dir = os.path.join(tb_save_path, subdir_str, 'plots_best')
    os.makedirs(plots_dir, exist_ok=True)
    learn.plots_dir = plots_dir

   
    learn.evaluate_plot_over_layers(data_module, add_tensorboard=False)

    return subdir_str

def main(hyperparameter_configurations,last=False,evaluate_only=False, time_stamp="", resume_from_checkpoint=None):
    exit_code = 0
    for hyperparmeters in hyperparameter_configurations:
        if "save_dir" not in hyperparmeters:
            # DATA_DIR (datasets.py) is $RESNET_TURNPIKE_DATA_DIR if set, otherwise ./data
            hyperparmeters["tb_save_path"] = os.path.join(DATA_DIR, "tb_logs")

        try:
            run_experiment(**hyperparmeters, last=last,evaluate_only=evaluate_only,time_stamp=time_stamp, resume_from_checkpoint=resume_from_checkpoint)
        except Exception as e:
            print("An error occurred:", e)
            traceback.print_exc()
            exit_code = 1  # Set exit code to 1 to indicate failure

    return exit_code

if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Run experiments based on hyperparameter configurations.")
    parser.add_argument(
        "config_file",
        type=str,
        help="Path to the JSON file containing hyperparameter configurations."
    )
    parser.add_argument(
        "--last",
        action="store_true",
        help="Use the last checkpoint (last.ckpt) instead of the best model checkpoint (best_model*.ckpt)."
    )
    parser.add_argument(
        "--evaluate_only",
        action="store_true",
        help="Skip training and only evaluate the checkpoint of an existing run (see --time_stamp), writing plots_best/"
    )
    parser.add_argument(
        "--time_stamp",
        type=str,
        default="",
        help="With --evaluate_only: timestamp of the run folder to evaluate, e.g. 01_05_2026_20-38-53"
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint file to resume training from"
    )

    # Parse arguments
    args = parser.parse_args()

    # Load configurations from the JSON file
    try:
        with open(args.config_file, "r") as f:
            hyperparameter_configurations = json.load(f)
    except FileNotFoundError:
        print(f"Error: File not found at {args.config_file}")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"Error: Failed to parse JSON file at {args.config_file}")
        sys.exit(1)

    # Pass configurations to the main function
    exit_code = main(hyperparameter_configurations, 
                    last=args.last, 
                    evaluate_only=args.evaluate_only,
                    time_stamp=args.time_stamp, 
                    resume_from_checkpoint=args.resume_from_checkpoint)
    sys.exit(exit_code)
