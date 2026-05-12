import os
import time
import argparse
import numpy as np

from data.download_mnist import get_data
from cnn.model import Sequential
from cnn.layers import Conv2D, MaxPool2D, Flatten, Dense, ReLU, Softmax, Dropout
from cnn.losses import CategoricalCrossEntropy
from cnn.optimizers import SGD, Adam
from cnn.trainer import Trainer
from metrics.evaluate import calculate_metrics, display_results
import visualization.plots as plots

def build_model(input_shape=(1, 28, 28), dropout_rate=0.0):
    model = Sequential()
    model.add(Conv2D(filters=32, kernel_size=3, padding='same', input_shape=input_shape))
    model.add(ReLU())
    model.add(MaxPool2D(pool_size=2, stride=2))
    
    model.add(Conv2D(filters=64, kernel_size=3, padding='same'))
    model.add(ReLU())
    model.add(MaxPool2D(pool_size=2, stride=2))
    
    model.add(Flatten())
    
    model.add(Dense(128))
    model.add(ReLU())
    if dropout_rate > 0:
        model.add(Dropout(dropout_rate))
        
    model.add(Dense(10))
    model.add(Softmax())
    
    return model

def main():
    parser = argparse.ArgumentParser(description="CNN From Scratch - MNIST Classifier")
    parser.add_argument('--train', type=str, default=None, help="Path to training data CSV")
    parser.add_argument('--test', type=str, default=None, help="Path to test data CSV")
    parser.add_argument('--epochs', type=int, default=20, help="Number of training epochs")
    parser.add_argument('--batch-size', type=int, default=32, dest='batch_size', help="Mini-batch size")
    parser.add_argument('--lr', type=float, default=0.001, help="Initial learning rate")
    parser.add_argument('--lr-schedule', type=str, default='constant', choices=['constant', 'step', 'cosine', 'experimental', 'experiment-2'], dest='lr_schedule', help="LR Schedule")
    parser.add_argument('--optimizer', type=str, default='adam', choices=['sgd', 'momentum', 'adam'], help="Optimizer")
    parser.add_argument('--dropout', type=float, default=0.0, help="Dropout rate")
    parser.add_argument('--save-model', action='store_true', dest='save_model', help="Save weights after training")
    parser.add_argument('--load-model', type=str, dest='load_model', help="Load weights and skip training")
    parser.add_argument('--no-plots', action='store_true', dest='no_plots', help="Skip plot generation")
    args = parser.parse_args()

    print("Loading data...")
    train_data, test_data = get_data(args.train, args.test, data_dir='data/mnist')
    
    # Validation data is same as test data based on normal ML scratch habits for concise setup
    print(f"Train data shape: {train_data[0].shape}, Test data shape: {test_data[0].shape}")

    model = build_model(input_shape=(1, 28, 28), dropout_rate=args.dropout)

    loss_fn = CategoricalCrossEntropy()
    if args.optimizer == 'sgd':
        optimizer = SGD(lr=args.lr, momentum=0.0)
    elif args.optimizer == 'momentum':
        optimizer = SGD(lr=args.lr, momentum=0.9)
    else:
        optimizer = Adam(lr=args.lr)

    model.compile(loss_fn, optimizer)

    dummy_X = np.zeros((1, 1, 28, 28))
    model.forward(dummy_X, training=False)

    if args.load_model:
        print(f"Loading model weights from {args.load_model}...")
        model.load(args.load_model)
        history = None
        total_time = 0.0
        final_lr = args.lr
    else:
        print("Starting training...")
        start_time = time.time()
        trainer = Trainer(model, train_data, test_data, 
                          epochs=args.epochs, batch_size=args.batch_size,
                          lr_schedule=args.lr_schedule, lr_init=args.lr)
        history = trainer.train()
        total_time = time.time() - start_time
        final_lr = optimizer.lr

        if args.save_model:
            os.makedirs('outputs/checkpoints', exist_ok=True)
            save_path = 'outputs/checkpoints/model_weights.npz'
            model.save(save_path)
            print(f"Model weights saved to {save_path}")

    print("\nEvaluating on test set...")
    val_pred_list = []
    X_test, y_test = test_data
    for i in range(0, len(X_test), args.batch_size):
        end_idx = min(i + args.batch_size, len(X_test))
        batch_pred = model.forward(X_test[i:end_idx], training=False)
        val_pred_list.append(batch_pred)
    y_pred = np.vstack(val_pred_list)

    metrics = calculate_metrics(y_test, y_pred, num_classes=10)
    display_results(metrics, args.epochs if not args.load_model else 0, total_time, final_lr)

    if not args.no_plots:
        print("Generating and saving plots...")
        if history is not None:
            plots.plot_history(history)
            plots.generate_training_dashboard(history, metrics['cm'])
        plots.plot_confusion_matrix(metrics['cm'])
        plots.plot_sample_predictions(X_test, y_test, y_pred)
        print("Plots saved to: outputs/plots/")

if __name__ == "__main__":
    main()
