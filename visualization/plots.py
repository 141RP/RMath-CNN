import os
import numpy as np
import matplotlib.pyplot as plt

def save_plot(filename, output_dir='outputs/plots/'):
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, filename), dpi=150, bbox_inches='tight')
    plt.close()

def plot_history(history, output_dir='outputs/plots/'):
    epochs = range(1, len(history['loss']) + 1)
    
    plt.figure()
    plt.plot(epochs, history['loss'], 'b-', label='Train Loss')
    plt.plot(epochs, history['val_loss'], 'r--', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    save_plot('loss_curve.png', output_dir)
    
    plt.figure()
    plt.plot(epochs, history['acc'], 'b-', label='Train Accuracy')
    plt.plot(epochs, history['val_acc'], 'r--', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    save_plot('accuracy_curve.png', output_dir)

    plt.figure()
    plt.plot(epochs, history['lr'], 'g-')
    plt.title('Learning Rate Schedule')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    save_plot('lr_schedule.png', output_dir)

    plt.figure()
    plt.bar(epochs, history['time_per_epoch'], color='c')
    plt.title('Time per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Seconds')
    save_plot('time_per_epoch.png', output_dir)

def plot_confusion_matrix(cm, classes=range(10), output_dir='outputs/plots/'):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    save_plot('confusion_matrix.png', output_dir)

def plot_sample_predictions(X_test, y_true, y_pred, num_samples=25, output_dir='outputs/plots/'):
    y_true_cls = np.argmax(y_true, axis=1)
    y_pred_cls = np.argmax(y_pred, axis=1)
    
    indices = np.random.choice(len(X_test), num_samples, replace=False)
    
    plt.figure(figsize=(10, 10))
    for i, idx in enumerate(indices):
        plt.subplot(5, 5, i + 1)
        img = X_test[idx][0]
        plt.imshow(img, cmap='gray')
        plt.axis('off')
        
        true_label = y_true_cls[idx]
        pred_label = y_pred_cls[idx]
        color = 'green' if true_label == pred_label else 'red'
        plt.title(f"T:{true_label} P:{pred_label}", color=color)
        
    plt.tight_layout()
    save_plot('sample_predictions.png', output_dir)

def generate_training_dashboard(history, cm, output_dir='outputs/plots/'):
    fig = plt.figure(figsize=(15, 10))
    epochs = range(1, len(history['loss']) + 1)
    
    plt.subplot(2, 3, 1)
    plt.plot(epochs, history['loss'], 'b-', label='Train')
    plt.plot(epochs, history['val_loss'], 'r--', label='Val')
    plt.title('Loss')
    plt.legend()
    
    plt.subplot(2, 3, 2)
    plt.plot(epochs, history['acc'], 'b-', label='Train')
    plt.plot(epochs, history['val_acc'], 'r--', label='Val')
    plt.title('Accuracy')
    plt.legend()
    
    plt.subplot(2, 3, 3)
    plt.plot(epochs, history['lr'], 'g-')
    plt.title('Learning Rate')
    
    plt.subplot(2, 3, 4)
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    
    plt.subplot(2, 3, 5)
    plt.bar(epochs, history['time_per_epoch'], color='c')
    plt.title('Time (s)')
    
    plt.tight_layout()
    save_plot('training_dashboard.png', output_dir)
