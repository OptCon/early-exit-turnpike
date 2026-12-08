import time
import lightning.pytorch as pl
from lightning.pytorch.utilities.rank_zero import rank_zero_info


class EpochStatusLogger(pl.Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_start_time = time.time()
        rank_zero_info(
            f"[epoch {trainer.current_epoch + 1}/{trainer.max_epochs}] started"
        )

    def on_train_epoch_end(self, trainer, pl_module):
        elapsed = time.time() - self.epoch_start_time

        metrics = trainer.callback_metrics
        metric_str = ", ".join(
            f"{k}={float(v):.4g}"
            for k, v in metrics.items()
            if getattr(v, "numel", lambda: 0)() == 1
        )

        rank_zero_info(
            f"[epoch {trainer.current_epoch + 1}/{trainer.max_epochs}] "
            f"finished in {elapsed:.1f}s"
            + (f" | {metric_str}" if metric_str else "")
        )

        