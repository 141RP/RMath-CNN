import numpy as np

def calculate_metrics(y_true, y_pred, num_classes=10):
    y_true_cls = np.argmax(y_true, axis=1)
    y_pred_cls = np.argmax(y_pred, axis=1)
    
    accuracy = np.mean(y_true_cls == y_pred_cls)
    
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true_cls, y_pred_cls):
        cm[t, p] += 1
        
    precisions = []
    recalls = []
    f1_scores = []
    
    print("\nPER-CLASS BREAKDOWN")
    print("─────────────────────────────────────")
    print(f"{'Class':<6} {'Precision':<10} {'Recall':<10} {'F1':<10}")
    
    for i in range(num_classes):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        
        print(f"{i:<6} {precision*100:>5.1f}%     {recall*100:>5.1f}%    {f1*100:>5.1f}%")
        
    print("─────────────────────────────────────")
    
    macro_precision = np.mean(precisions)
    macro_recall = np.mean(recalls)
    macro_f1 = np.mean(f1_scores)
    
    return {
        'accuracy': accuracy,
        'precision': macro_precision,
        'recall': macro_recall,
        'f1': macro_f1,
        'cm': cm
    }

def display_results(metrics, epochs_trained, total_time, final_lr):
    print("══════════════════════════════════════════")
    print("CNN FROM SCRATCH — EVALUATION RESULTS")
    print("══════════════════════════════════════════")
    print(f"Epochs trained : {epochs_trained}")
    print(f"Total time     : {total_time:.1f}s")
    print(f"Final LR       : {final_lr:.6f}")
    print("METRICS (Test Set)")
    print("─────────────────────────────────────")
    print(f"Accuracy   : {metrics['accuracy']*100:.2f}%")
    print(f"Precision  : {metrics['precision']*100:.2f}%  (macro)")
    print(f"Recall     : {metrics['recall']*100:.2f}%  (macro)")
    print(f"F1 Score   : {metrics['f1']*100:.2f}%  (macro)")
