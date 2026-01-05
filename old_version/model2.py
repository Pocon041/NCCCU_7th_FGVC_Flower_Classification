import torch
import torch.nn as nn
from torchvision.models import resnet50
from torch.optim import Adam
from torch.nn import CrossEntropyLoss
import data_process as DP
import torchinfo
from torchinfo import summary
from typing import Callable
from torch.utils.data import DataLoader,Dataset
from tqdm.auto import tqdm
from timeit import default_timer as timer

device = "cuda" if torch.cuda.is_available() else "cpu"


model = resnet50(pretrained = True).to(device)

for param in model.parameters():
    param.requires_grad = False
    
num_classes = len(DP.cat_name_list)

model.fc = nn.Sequential(
    nn.Dropout(p=0.5,inplace=True),
    nn.Linear(model.fc.in_features, num_classes)
)

# 模型信息
# summary(model, input_size=(32, 3, 224, 224), col_names=["input_size", "output_size", "num_params", "trainable"], col_width=20, row_settings=["var_names"])

def accuracy_fn(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    '''
    param；
    y_pred: 预测结果，是一个一维张量，大小为batch_size，其中每个元素是预测的类别索引
    y_true: 样本的真实类别标签
    
    return：
    float：表示百分比形式的准确率
    '''
    
    if not isinstance(y_pred, torch.Tensor) or not isinstance(y_true, torch.Tensor):
        raise TypeError("[ERROR 预测值和标签值必须是一维张量")
    if y_pred.size(0) != y_true.size(0):
        raise ValueError("[ERROR] 预测值和标签必须有相同数量")
    
    correct = torch.eq(y_pred,y_true).sum().item()
    acc = (correct / len(y_true)) * 100
    
    return acc

criterion = CrossEntropyLoss()
optimiser = Adam(model.fc.parameters())

def train_step(model: nn.Module,
               train_dataloader : DataLoader,
               criterion : nn.Module,
               acc_fn : Callable[[torch.Tensor, torch.Tensor],float],
               optimiser : torch.optim.Optimizer,
               device: str = device
               ):
    print("  Entering train_step...")
    train_loss, train_acc = 0,0
    
    model.train()
    
    for batch, (X,y) in enumerate(train_dataloader):
        print(f"    Processing batch {batch}...")
        X,y = X.to(device),y.to(device)
        
        y_pred_logits = model(X)
        y_preds = torch.argmax(torch.softmax(y_pred_logits,dim=1),dim=1)
        
        loss = criterion(y_pred_logits,y)
        train_loss += loss.item()
        
        acc = acc_fn(y_preds,y)
        train_acc += acc
        
        optimiser.zero_grad()
        
        loss.backward()
        
        optimiser.step()
    
    train_loss = train_loss / len(train_dataloader)
    train_acc = train_acc / len(train_dataloader)
    
    return train_loss,train_acc

def val_step(model : nn.Module,
             val_dataloader : DataLoader,
             criterion : nn.Module,
             acc_fn : Callable[[torch.Tensor, torch.Tensor] ,float],
             device : str = device
             ):
    val_loss, val_acc = 0, 0
    
    model.eval()
    
    with torch.inference_mode():
        for batch, (X,y) in enumerate(val_dataloader):
            X,y = X.to(device),  y.to(device)
            
            y_pred_logits = model(X)
            y_preds = torch.argmax(torch.softmax(y_pred_logits,dim=1),dim=1)
            
            loss = criterion(y_pred_logits, y)
            val_loss += loss.item()
            
            acc = acc_fn(y_preds,y)
            val_acc += acc
        
        val_loss = val_loss / len(val_dataloader)
        val_acc = val_acc / len(val_dataloader)
        
    return val_loss, val_acc

def train_model(model : nn.Module,
                train_dataloader : DataLoader,
                val_dataloader : DataLoader,
                criterion : nn.Module,
                acc_fn : Callable[[torch.Tensor, torch.Tensor],float],
                optimiser : torch.optim.Optimizer,
                num_epochs = 3
                ):
    results = {"train_loss" : [],
               "train_acc" : [],
               "val_loss" : [],
               "val_acc" : []
               }
    for epoch in tqdm(range(num_epochs)):
        print(f"\n--- Starting Epoch {epoch+1} ---")
        train_loss, train_acc = train_step(model,train_dataloader,criterion,acc_fn,optimiser)
        val_loss, val_acc = val_step(model, val_dataloader, criterion, acc_fn)
        
        print(f"Epoch{epoch+1}: | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} | Val_Acc: {val_acc:.2f}%")
        
        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["val_loss"].append(val_loss)
        results["val_acc"].append(val_acc)
        
    return results

if __name__ == '__main__':

    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    start_time = timer()

    model_results = train_model(model,DP.train_dataloader,DP.val_dataloader,criterion,accuracy_fn,optimiser,num_epochs=10)

    end_time = timer()

    print(f"Total training time: {end_time - start_time:.3f} seconds")