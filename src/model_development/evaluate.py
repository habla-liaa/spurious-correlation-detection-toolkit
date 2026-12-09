import numpy as np
import torch
from sklearn.metrics import roc_auc_score, r2_score
from src.model_development.metrics import group_predictions


def run_inference(model, data_loader, is_classification_task, return_class_probs=False, loss_criterion=None):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    labels_list, predicts_list, ids_list, groups_list = [], [], [], []

    if is_classification_task:
        sm = torch.nn.Softmax(dim=1)

    with torch.no_grad():
        for data in data_loader:
            labels = data['labels'].long() if is_classification_task else data['labels'].float().unsqueeze(1)
            outputs = model(data['features'], data['lengths'])

            if loss_criterion is not None:
                loss = loss_criterion(outputs, labels)
                total_loss += loss.item()
                num_batches += 1

            if is_classification_task:
                if return_class_probs:
                    predicts = sm(outputs)
                else:
                    predicts = sm(outputs)[:, 1]
            else:
                predicts = outputs
            labels_list.extend(labels.cpu().numpy())
            predicts_list.extend(predicts.cpu().numpy())
            ids_list.extend(data['ids'])
            groups_list.extend(data['groups'])

    result = {
        'labels': labels_list,
        'predictions': predicts_list,
        'avg_loss': total_loss / max(num_batches, 1),
        'ids': ids_list,
        'groups': groups_list,
    }

    return result


def evaluate_loss(model, data_loader, loss_criterion, is_classification_task):
    inference = run_inference(model, data_loader, is_classification_task,
                              return_class_probs=False, loss_criterion=loss_criterion)
    labels = np.array(inference['labels'])
    predictions = np.array(inference['predictions'])
    groups = np.array(inference['groups'])

    grouped_labels, grouped_predicts, _ = group_predictions(labels, predictions, groups)

    if is_classification_task:
        if np.unique(grouped_labels).shape[0] < 2:
            metric_value = np.nan
        else:
            metric_value = roc_auc_score(grouped_labels, grouped_predicts)
    else:
        metric_value = r2_score(grouped_labels, grouped_predicts)

    model.train()
    return inference['avg_loss'], metric_value


def test(model, test_loader, is_classification_task=True):
    inference = run_inference(model, test_loader, is_classification_task=is_classification_task, 
                              return_class_probs=is_classification_task)

    model.train()
    return [inference['labels'], inference['predictions'], inference['groups'], inference['ids']]
