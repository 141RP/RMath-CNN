import time
from datetime import datetime
import numpy as np
from tqdm import tqdm
from metrics.csv_logger import CSVLogger

class Trainer:
    def __init__(self, model, train_data, val_data, epochs=10, batch_size=64,
                 lr_schedule='cosine', lr_init=0.001):
        self.model = model
        self.X_train, self.y_train = train_data
        self.X_val, self.y_val = val_data
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr_schedule = lr_schedule
        self.lr_init = lr_init
        self.logger = CSVLogger(experiment_name=lr_schedule)
        self.history = {
            'loss': [], 'val_loss': [], 
            'acc': [], 'val_acc': [],
            'lr': [], 'time_per_epoch': []
        }

    def _get_lr(self, epoch):
        if self.lr_schedule == 'constant':
            return self.lr_init
        elif self.lr_schedule == 'step':
            drop = 0.5
            epochs_drop = 5.0
            return self.lr_init * (drop ** (epoch // epochs_drop))
        elif self.lr_schedule == 'cosine':
            return self.lr_init * 0.5 * (1 + np.cos(np.pi * epoch / self.epochs))
        return self.lr_init

    def train(self):
        num_samples = self.X_train.shape[0]
        num_batches = int(np.ceil(num_samples / self.batch_size))

        running_loss = None
        loss_t1 = None
        loss_t2 = None
        for epoch in range(self.epochs):
            start_time = time.time()
            
            lr = self._get_lr(epoch)
            self.model.optimizer.lr = lr
            
            indices = np.arange(num_samples)
            np.random.shuffle(indices)
            X_shuffled = self.X_train[indices]
            y_shuffled = self.y_train[indices]

            epoch_loss = 0
            correct = 0
            
            lrs_used = []
            adjustments_used = []

            # Use min interval of 0 to fix tqdm update rate if needed
            progress_bar = tqdm(range(num_batches), desc=f"Epoch {epoch+1}/{self.epochs}")
            for i in progress_bar:
                start_idx = i * self.batch_size
                end_idx = min((i + 1) * self.batch_size, num_samples)
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]

                y_pred = self.model.forward(X_batch, training=True)
                loss = self.model.loss_fn.forward(y_pred, y_batch)
                
                if running_loss is None:
                    running_loss = loss
                else:
                    running_loss = 0.9 * running_loss + 0.1 * loss
                
                if self.lr_schedule == 'experimental':
                    alpha = 0.5
                    adjustment_term = 1.0 / ((1.0 + alpha * loss) ** 2)
                    new_lr = self.lr_init * adjustment_term
                    
                    if loss > 1.5 * running_loss and i > 10:
                        print(f"\\n[LR Update] Outlier loss detected ({loss:.4f} > avg {running_loss:.4f}). " 
                              f"Adjustment S={adjustment_term:.4f}. "
                              f"LR reduced from {self.model.optimizer.lr:.6f} to {new_lr:.6f}")
                    
                    self.model.optimizer.lr = new_lr
                    adjustments_used.append(adjustment_term)

                elif self.lr_schedule == 'experiment-2':
                    if loss_t1 is not None and loss_t2 is not None:
                        # Estimate curvature
                        curvature = loss - 2 * loss_t1 + loss_t2
                        
                        beta = 5.0
                        if curvature > 0:
                            # High or increasing curvature: reduce LR
                            adjustment = 1.0 / (1.0 + beta * curvature)
                        else:
                            # Low or negative curvature: cautious increase
                            adjustment = 1.05
                        
                        # Clip the new learning rate
                        min_lr = self.lr_init * 0.01
                        max_lr = self.lr_init * 2.0
                        old_lr = self.model.optimizer.lr
                        new_lr = np.clip(old_lr * adjustment, min_lr, max_lr)
                        
                        # Log if there is a significant adjustment
                        if curvature > 0.1 or curvature < -0.1:
                            print(f"\\n[LR Update] Curvature={curvature:.4f}, L_t={loss:.4f}, L_t-1={loss_t1:.4f}, L_t-2={loss_t2:.4f}. "
                                  f"Adj={adjustment:.4f}. LR changed from {old_lr:.6f} to {new_lr:.6f}")

                        self.model.optimizer.lr = new_lr

                loss_t2 = loss_t1
                loss_t1 = loss
                
                lrs_used.append(self.model.optimizer.lr)
                
                loss_grad = self.model.loss_fn.backward()
                self.model.backward(loss_grad)
                
                self.model.update_weights()

                epoch_loss += loss * len(X_batch)
                correct += np.sum(np.argmax(y_pred, axis=1) == np.argmax(y_batch, axis=1))
                
                progress_bar.set_postfix({'loss': f"{time.time()-start_time:.1f}s", 'B': i})

            train_loss = epoch_loss / num_samples
            train_acc = correct / num_samples

            # Run validation in batches to prevent OOM
            val_pred_list = []
            val_loss = 0
            for i in range(0, len(self.X_val), self.batch_size):
                end_idx = min(i + self.batch_size, len(self.X_val))
                X_val_batch = self.X_val[i:end_idx]
                y_val_batch = self.y_val[i:end_idx]
                
                pred_batch = self.model.forward(X_val_batch, training=False)
                val_pred_list.append(pred_batch)
                val_loss += self.model.loss_fn.forward(pred_batch, y_val_batch) * len(X_val_batch)

            y_val_pred = np.vstack(val_pred_list)
            val_loss = val_loss / len(self.X_val)
            val_acc = np.mean(np.argmax(y_val_pred, axis=1) == np.argmax(self.y_val, axis=1))

            end_time = time.time()
            epoch_time = end_time - start_time

            # Calculate parameter and gradient norms for the last batch
            grad_norm = 0.0
            param_norm = 0.0
            for layer in self.model.layers:
                params = getattr(layer, 'get_params', lambda: None)()
                grads = getattr(layer, 'get_grads', lambda: None)()
                if params:
                    for k, v in params.items():
                        param_norm += np.sum(v**2)
                if grads:
                    for k, v in grads.items():
                        if v is not None:
                            grad_norm += np.sum(v**2)
            param_norm = np.sqrt(param_norm)
            grad_norm = np.sqrt(grad_norm)

            avg_lr = np.mean(lrs_used)
            
            # Log to CSV
            stats = {
                'epoch': epoch + 1,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_acc': train_acc,
                'val_acc': val_acc,
                'current_lr': lrs_used[-1] if lrs_used else self._get_lr(epoch),
                'prev_lr': lrs_used[-2] if len(lrs_used) > 1 else self.lr_init,
                'batch_size': self.batch_size,
                'num_batches': num_batches,
                'num_samples': num_samples,
                'epoch_time': epoch_time,
                'param_norm': param_norm,
                'grad_norm': grad_norm
            }
            if self.lr_schedule == 'experimental':
                stats['alpha'] = 0.5
                stats['avg_adjustment_factor'] = np.mean(adjustments_used) if adjustments_used else 1.0
            elif self.lr_schedule == 'experiment-2':
                stats['avg_adjustment_factor'] = np.mean(adjustments_used) if adjustments_used else 1.0
                stats['avg_curvature'] = np.mean(curvatures_used) if 'curvatures_used' in locals() and curvatures_used else 0.0

            self.logger.log_epoch(stats)

            print(f"Epoch {epoch+1} - Loss: {train_loss:.4f} - Acc: {train_acc:.4f} - "
                  f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f} - Avg LR: {avg_lr:.6f} - Time: {epoch_time:.2f}s")

            self.history['loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(avg_lr)
            self.history['time_per_epoch'].append(epoch_time)

        return self.history
