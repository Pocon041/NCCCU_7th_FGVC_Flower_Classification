import torch
import torch.nn as nn
from tqdm.auto import tqdm
from typing import Callable

# Import from other project files
from model import model, criterion, optimiser, accuracy_fn, train_step
from data_torch_process import train_loader, val_loader

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"

def eval_step(model: nn.Module,
              val_dataloader: torch.utils.data.DataLoader,
              acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
              loss_fn: nn.Module,
              device: str = device):
    """
    Performs an evaluation step on the model.

    Args:
        model (nn.Module): The model to evaluate.
        val_dataloader (torch.utils.data.DataLoader): The dataloader for validation data.
        acc_fn (Callable): The accuracy function.
        loss_fn (nn.Module): The loss function.
        device (str): The device to run the calculations on.

    Returns:
        A tuple containing the validation loss and validation accuracy.
    """
    val_loss, val_acc = 0, 0
    model.eval()
    with torch.inference_mode():
        for X, y in val_dataloader:
            X, y = X.to(device), y.to(device)
            
            # Forward pass
            y_pred_logits = model(X)
            y_preds = torch.argmax(torch.softmax(y_pred_logits, dim=1), dim=1)
            
            # Calculate loss and accuracy
            loss = loss_fn(y_pred_logits, y)
            val_loss += loss.item()
            
            acc = acc_fn(y_preds, y)
            val_acc += acc
            
    # Calculate average loss and accuracy
    val_loss /= len(val_dataloader)
    val_acc /= len(val_dataloader)
    
    return val_loss, val_acc

def train(model: nn.Module,
          train_dataloader: torch.utils.data.DataLoader,
          val_dataloader: torch.utils.data.DataLoader,
          optimiser: torch.optim.Optimizer,
          loss_fn: nn.Module,
          acc_fn: Callable[[torch.Tensor, torch.Tensor], float],
          epochs: int,
          device: str = device):
    """
    Main training and evaluation loop.

    Args:
        model (nn.Module): The model to train.
        train_dataloader (torch.utils.data.DataLoader): Dataloader for training data.
        val_dataloader (torch.utils.data.DataLoader): Dataloader for validation data.
        optimiser (torch.optim.Optimizer): The optimizer.
        loss_fn (nn.Module): The loss function.
        acc_fn (Callable): The accuracy function.
        epochs (int): The number of epochs to train for.
        device (str): The device to run the calculations on.
    """
    for epoch in tqdm(range(epochs)):
        train_loss, train_acc = train_step(model=model,
                                           train_dataloader=train_dataloader,
                                           acc_fn=acc_fn,
                                           optimiser=optimiser,
                                           device=device)

        val_loss, val_acc = eval_step(model=model,
                                      val_dataloader=val_dataloader,
                                      acc_fn=acc_fn,
                                      loss_fn=loss_fn,
                                      device=device)

        print(f"Epoch: {epoch+1} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.2f}%")

if __name__ == '__main__':
    # Set hyperparameters
    EPOCHS = 10
    
    # Set random seeds
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    
    # Start training
    train(model=model,
          train_dataloader=train_loader,
          val_dataloader=val_loader,
          optimiser=optimiser,
          loss_fn=criterion,
          acc_fn=accuracy_fn,
          epochs=EPOCHS,
          device=device)
          
    # Save the trained model
    torch.save(model.state_dict(), 'flower_model.pth')
    print("Model saved to flower_model.pth")
