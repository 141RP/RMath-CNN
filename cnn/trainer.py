import time
import numpy as np
from tqdm import tqdm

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

            # Use min interval of 0 to fix tqdm update rate if needed
            progress_bar = tqdm(range(num_batches), desc=f"Epoch {epoch+1}/{self.epochs}")
            for i in progress_bar:
                start_idx = i * self.batch_size
                end_idx = min((i + 1) * self.batch_size, num_samples)
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]

                y_pred = self.model.forward(X_batch, training=True)
                loss = self.model.loss_fn.forward(y_pred, y_batch)
                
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

            print(f"Epoch {epoch+1} - Loss: {train_loss:.4f} - Acc: {train_acc:.4f} - "
                  f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f} - LR: {lr:.6f} - Time: {epoch_time:.2f}s")

            self.history['loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(lr)
            self.history['time_per_epoch'].append(epoch_time)

        return self.history
