import csv, os, time
import pytorch_lightning as pl


class TimingCallback(pl.Callback):
    """Per-epoch train/val wall time -> timings.csv (+ W&B)."""

    def __init__(self, path="timings.csv"):
        self.path, self.val_s, self.cum_train, self.cum_val = path, 0.0, 0.0, 0.0

    def on_train_epoch_start(self, trainer, pl_module):
        self.t_epoch, self.val_s = time.time(), 0.0

    def on_validation_start(self, trainer, pl_module):
        self.t_val = time.time()

    def on_validation_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self.val_s += time.time() - self.t_val

    def on_train_epoch_end(self, trainer, pl_module):
        # end-of-epoch validation runs before this hook, so val_s is complete here
        epoch_s = time.time() - self.t_epoch
        train_s = epoch_s - self.val_s
        self.cum_train += train_s
        self.cum_val += self.val_s
        row = dict(epoch=trainer.current_epoch, epoch_s=epoch_s, train_s=train_s,
                   val_s=self.val_s, cum_train_s=self.cum_train, cum_val_s=self.cum_val)
        if trainer.global_rank == 0:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            new = not os.path.exists(self.path)
            with open(self.path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=row)
                if new:
                    w.writeheader()
                w.writerow(row)
            try:
                import wandb
                if wandb.run:
                    wandb.log({f"time/{k}": v for k, v in row.items()}, commit=False)
            except ImportError:
                pass
