"""Flower client: one FlowerClient per topology node. The strategy tells each
node per round whether it is the head or a neighbour (see fit())."""

import copy
from collections import OrderedDict
from typing import Dict, Tuple, List
from flwr.common import Context, NDArrays, Scalar

import json
import torch
import numpy as np
import flwr as fl
from models import build_model, train, test, compute_prob_matrix, softmax_distance, unpack_ndarrays, load_weights

torch.use_deterministic_algorithms(True, warn_only=True)

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, trainloader, validationloader, num_classes, dataset, seed):
        node_seed = seed #every node starts from the same seed (same initial weights)
        np.random.seed(node_seed)
        torch.manual_seed(node_seed)

        super().__init__()
        self.cid = int(cid)
        self.validation_loaders = validationloader
        self.trainloader = trainloader[cid]
        self.validationloader = validationloader[cid]
        self.local_acc = None
        self.model = build_model(dataset, num_classes)
        self.num_classes = num_classes
        self.device = torch.device("cpu")

        self.val_counts = [0] * self.num_classes
        for _, labels in self.validationloader:
            for c in range(self.num_classes):
                self.val_counts[c] += (labels == c).sum().item()

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.Tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def get_parameters(self, config: Dict[str, Scalar]):
        return [ val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_local_acc(self, acc):
        self.local_acc = acc

    def get_local_acc(self):
        return self.local_acc

    def get_properties(self, config: Dict[str, Scalar]) -> Dict[str, Scalar]:
        return {"partition_id": self.cid}

    def _make_optimizer(self, config):
        if config['optimizer'] == 'sgd':
            return torch.optim.SGD(self.model.parameters(), lr=config['lr'], momentum=config['momentum'])
        return torch.optim.Adam(self.model.parameters(), lr=config['lr'])

    @staticmethod
    def _num_samples(loader):
        # samples, not batches; dataless nodes hold '' instead of a loader
        return len(loader.dataset) if loader != '' else 0

    def fit(self, parameters, config):
        torch.manual_seed(config['seed'])
        self.set_parameters(parameters)

        if self.trainloader != '':
            self.trainloader.generator.manual_seed(config['seed'])

        if int(config['comm_round']) <= config['warmup_rounds']:
            epochs = config['warmup_epochs']
        else:
            epochs = config['local_epochs']

        if config['strategy'] in ('gossip', 'navg'):
            return self._fit_gossip(config, epochs)

        # vanilla: only the head trains; neighbours run train() with 0 epochs
        # (validation pass only) on their stored parameters
        is_head = config['head_cid'] == self.cid
        aggregation = config['aggregation']
        nature = config['nature']

        optim = self._make_optimizer(config) if is_head else None
        _, metrics_val_distr, recall_own, training_time = train(
            self.model, self.trainloader, self.validationloader,
            optim, epochs if is_head else 0, self.num_classes, nature, self.device
        )
        if not is_head:
            training_time = 0.
        if self._num_samples(self.validationloader) == 0:
            metrics_val_distr = 0.

        metrics = {
            'acc_val_distr': metrics_val_distr,
            'cid': self.cid,
            'centroid': json.dumps(recall_own.tolist() if is_head else []),
            'prob_matrix': json.dumps([]),
            'training_time': training_time,
            'HEAD': 'YES' if is_head else 'NO',
        }

        # per-class signals for approach_2 / approach_2b (see aggregate.py)
        if aggregation in ('approach_2', 'approach_2b'):
            head_val = self.validation_loaders[config['head_cid']]
            recall_head = recall_own if is_head else test(self.model, head_val, self.num_classes, nature, self.device)[2]
            metrics['recall_own'] = json.dumps(recall_own.tolist())
            metrics['recall_head'] = json.dumps(recall_head.tolist())
            metrics['own_val_has'] = json.dumps([count > 0 for count in self.val_counts])
        if aggregation == 'approach_2':
            prob_matrix, _ = compute_prob_matrix(self.model, head_val, self.num_classes, nature, self.device)
            metrics['prob_matrix'] = json.dumps(prob_matrix.flatten().tolist())
        if aggregation == 'approach_2b' and not is_head:
            head_model = copy.deepcopy(self.model)
            load_weights(head_model, unpack_ndarrays(config['head_params']))
            metrics['dist_N'] = json.dumps(softmax_distance(self.model, head_model, self.validationloader, self.num_classes, nature, self.device))
        if aggregation == 'ubar':  # stage 2: loss on the head's val set
            metrics['loss_head'] = test(self.model, self.validation_loaders[config['head_cid']], self.num_classes, nature, self.device)[0]

        return self.get_parameters({}), self._num_samples(self.trainloader), metrics

    def _fit_gossip(self, config, epochs):
        """gossip/navg: plain local training; the exchange happens in the strategy."""
        optim = self._make_optimizer(config)
        _, metrics_val_distr, _, training_time = train(
            self.model, self.trainloader, self.validationloader,
            optim, epochs, self.num_classes, config['nature'], self.device
        )
        if self._num_samples(self.validationloader) == 0:
            metrics_val_distr = 0.
        return self.get_parameters({}), self._num_samples(self.trainloader), {
            'acc_val_distr': metrics_val_distr,
            'cid': self.cid,
            'centroid': json.dumps([]),
            'prob_matrix': json.dumps([]),
            'training_time': training_time,
            'HEAD': 'YES' if config['head_cid'] == self.cid else 'NO',
        }

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]):
        """Score `parameters` on this node's validation set (no training)."""
        torch.manual_seed(config['seed'])
        self.set_parameters(parameters)
        loss, accuracy, _, macro_f1 = test(self.model, self.validationloader, self.num_classes, config['nature'], self.device)
        return float(loss), self._num_samples(self.validationloader), {'acc_val': accuracy, 'macro_f1_val': macro_f1 , 'cid': self.cid}

def generate_client_fn(cids, trainloaders, validationloaders, num_classes, dataset, seed):
    def client_fn(context: Context):
        partition_id = int(context.node_config["partition-id"])
        return FlowerClient(cids[partition_id], trainloader=trainloaders, validationloader=validationloaders, num_classes=num_classes, dataset=dataset, seed=seed).to_client()
    return client_fn

def cli_eval_distr_results(metrics: List[Tuple[int, Dict[str, float]]]) -> Dict[str, List]:
    """evaluate() metrics as per-node lists (no averaging)."""
    acc = []
    cids = []
    for num_examples, m in metrics:
        acc.append(m['acc_val'])
        cids.append(m['cid'])
    return {"acc_val": acc, "cid": cids}

def cli_val_distr(metrics: List[Tuple[int, Dict[str, float]]]) -> Dict[str, List]:
    """fit() metrics as per-node lists (no averaging)."""
    acc = []
    cids = []
    centroid = []
    prob_matrix = []
    training_time = []
    for num_examples, m in metrics:
        acc.append(m['acc_val_distr'])
        cids.append(m['cid'])
        centroid.append(m['centroid'])
        prob_matrix.append(m['prob_matrix'])
        training_time.append(m['training_time'])
    return {"acc_val_distr": acc, "cid": cids, "centroid": centroid, "prob_matrix": prob_matrix, "training_time": training_time}
