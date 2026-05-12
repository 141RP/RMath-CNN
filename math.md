# Mathematical Intuition for Experimental Learning Rate Schedule

## Background
The provided context discusses designing a robust custom loss function. A standard loss function like Mean Squared Error (MSE), $L = t^2$ where $t = |y - \hat{y}|$, has a gradient of $2t$. This means the gradient grows linearly with the error. For very large errors (outliers), this causes massive gradient updates that can destabilize training.

To address this, a bounded loss function is proposed:
$$L = \frac{t^2}{1 + t^2}$$

The derivative of this loss with respect to the error $t$ is:
$$\frac{dL}{dt} = \frac{2t}{(1+t^2)^2}$$

When the error $t$ is large, the denominator $(1+t^2)^2$ dominates, and the gradient approaches 0. This results in "conservative, slow but stable updates" when the model makes a huge mistake, robustifying it against outliers.

## Implementation Derivation
Instead of rewriting the internal loss functions and their derivatives across the entire network, we can simulate this robust behavior by dynamically adjusting the learning rate.

In standard gradient descent, the weight update is:
$$\Delta w = -\eta \nabla L_{std}$$

If we want the update to behave like the robust loss function, we want:
$$\Delta w_{robust} = -\eta \nabla L_{robust}$$

Comparing the gradients:
$$\nabla L_{robust} = \nabla L_{std} \cdot \frac{1}{(1+t^2)^2}$$

Since $t^2$ is exactly the standard loss $L_{std}$ (for MSE) and roughly proportional to error for others, we can approximate the scaling factor $S$ based on the current batch loss:
$$S = \frac{1}{(1 + \alpha \cdot L_{batch})^2}$$
Where $\alpha$ is a hyperparameter to control the sensitivity. 

We then dynamically set the learning rate for each batch:
$$\eta_{dynamic} = \eta_{init} \cdot S$$

## Behavior
- **Low Loss**: When $L_{batch}$ is small, $S \approx 1$, and $\eta_{dynamic} \approx \eta_{init}$. The model trains normally.
- **High Loss (Outlier)**: When $L_{batch}$ is large, $S$ becomes very small. The learning rate drops significantly. This explicitly implements the "conservative gradient" behavior from the $p \le q$ regimes in the original derivations, preventing large disruptive updates.
- **Parameters**: 
  - $\alpha$: Sensitivity scaling factor. Set to `0.5` by default to avoid vanishing learning rates for normal initial losses.
  - Exponent: Set to `2` based on the $p=q=2$ derivation.

---

## CSV Logging Details
For this experiment, a dedicated CSV log file is automatically generated in the `outputs/logs/` directory. The file name follows the format `<experiment_name>_<timestamp>.csv`.

Alongside standard metrics (loss, accuracy, epoch duration), the CSV explicitly logs the following variables derived from this algorithm:
- **`alpha`**: The static hyperparameter used to scale the loss inside the adjustment term (defaults to 0.5).
- **`avg_adjustment_factor`**: The calculated $S$ multiplier averaged over all batches within that epoch. This allows you to track exactly how much the learning rate was penalized due to outliers throughout the epoch.
- **`grad_norm` & `param_norm`**: The gradient and parameter norms calculated at the final batch of the epoch, helpful for monitoring the direct stability impact of the dynamic learning rate.
