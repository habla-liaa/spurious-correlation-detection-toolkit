import torch
import pandas as pd
from src.model_development import architectures as model_module
from src.model_development.evaluate import evaluate_loss


def get_early_stopping_name(**kwargs):
    if kwargs.get('early_stopping', None):
        early_params = {} if isinstance(kwargs['early_stopping'], bool) else kwargs['early_stopping']
        metric = early_params.get('metric', 'loss')
        patience = early_params.get('patience', None)
        min_epochs = early_params.get('min_epochs', 1)
        return f"-earlystop-{metric}-patience_{patience}-minEpochs_{min_epochs}"
    return "-no_earlystop"


def train(train_loader, val_loader, in_channels, amount_classes, model_params, indent=0):
    model_name = model_params['name']
    model_class = getattr(model_module, model_name)
    
    model_params['in_channels'] = in_channels
    model_params['num_classes'] = amount_classes
    model = model_class(**model_params)
    model.to(model_params['model_device'])

    is_classification_task = model_params.get('task_type', 'classifier') == 'classifier'
    if is_classification_task:
        loss_criterion = torch.nn.CrossEntropyLoss()
        default_metric_name = 'auc'
    else:
        loss_criterion = torch.nn.MSELoss()
        default_metric_name = 'r2'
    
    optimizer = torch.optim.Adam(model.parameters(), lr=model_params.get('learning_rate', 0.0001))
    loss_tracker = []
    model.train()
    
    early_stopping = model_params.get('early_stopping', None)
    if early_stopping:
        early_params = {} if isinstance(model_params['early_stopping'], bool) else model_params['early_stopping']
        patience = early_params.get('patience', None)
        metric_name = early_params.get('metric', 'loss')
        if metric_name not in ['loss', 'auc']:
            raise ValueError(f"Invalid early stopping metric: {metric_name}. Must be 'loss' or 'auc'.")
        min_epochs = early_params.get('min_epochs', 1)
        initial_loss, initial_metric_value = evaluate_loss(model, val_loader, loss_criterion, is_classification_task)
        loss_tracker.append({'split': 'val', 'epoch': 0, 'loss': initial_loss, default_metric_name: initial_metric_value})
        counter, best_metric_value = 0, None
    best_epoch = None

    for epoch in range(model_params['epochs']): 
        epoch_loss = 0.0
        num_batches = 0
        for _, data in enumerate(train_loader):
            optimizer.zero_grad()

            labels = data['labels'].long() if is_classification_task else data['labels'].float().unsqueeze(1)
            outputs = model(data['features'], data['lengths'])

            loss = loss_criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1
        train_loss = epoch_loss / max(num_batches, 1)
        loss_tracker.append({'split': 'train', 'epoch': epoch+1, 'loss': train_loss})
    
        if early_stopping:
            val_loss, val_metric_value = evaluate_loss(model, val_loader, loss_criterion, is_classification_task)
            loss_tracker.append({'split': 'val', 'epoch': epoch+1, 'loss': val_loss, default_metric_name: val_metric_value})
            
            if epoch + 1 < min_epochs:
                continue
            current_value = val_loss if metric_name == 'loss' else val_metric_value
            improved = best_metric_value is None or (current_value < best_metric_value if metric_name == 'loss' else current_value > best_metric_value)
            if improved:
                best_metric_value, best_epoch, counter = current_value, epoch + 1, 0
            else:
                counter += 1
                if not patience or counter >= patience:
                    break

    if early_stopping and best_epoch is None:
        best_epoch = epoch + 1
    return model, pd.DataFrame(loss_tracker), best_epoch
