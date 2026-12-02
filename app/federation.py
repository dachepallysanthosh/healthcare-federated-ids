"""Actual Flower Server and FedAvg connected by in-process client proxies."""

from math import isfinite

from flwr.client import NumPyClient
from flwr.common import DisconnectRes, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import Server, SimpleClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from app.evaluation import classification, summary
from app.model import FlowMLP, fit, loss_on, parameters, scores, set_parameters

CELLS = ("tn", "fp", "fn", "tp")


def aggregate_confusion_counts(results):
    return {cell: sum(metrics[cell] for _, metrics in results) for cell in CELLS}


class GatewayClient(NumPyClient):
    def __init__(self, train, validation, settings, index):
        self.train = train
        self.validation = validation
        self.settings = settings
        self.index = index
        self.model = FlowMLP(train[0].shape[1])

    def get_parameters(self, config):
        return parameters(self.model)

    def fit(self, arrays, config):
        set_parameters(self.model, arrays)
        x, y = self.train
        seed = self.settings.seed + 1000 * config["round"] + self.index
        fit(self.model, x, y, self.settings.local_epochs, seed,
            self.settings.batch_size, self.settings.learning_rate)
        return parameters(self.model), len(y), {}

    def evaluate(self, arrays, config):
        set_parameters(self.model, arrays)
        x, y = self.validation
        result = classification(y, scores(self.model, x))["confusion_matrix"]
        return loss_on(self.model, x, y), len(y), dict(zip(CELLS, result[0] + result[1]))


class InProcessProxy(ClientProxy):
    def __init__(self, cid, client):
        super().__init__(cid)
        self.node_id = int(cid)
        self.client = client.to_client()

    def get_properties(self, ins, timeout, group_id):
        return self.client.get_properties(ins)

    def get_parameters(self, ins, timeout, group_id):
        return self.client.get_parameters(ins)

    def fit(self, ins, timeout, group_id):
        return self.client.fit(ins)

    def evaluate(self, ins, timeout, group_id):
        return self.client.evaluate(ins)

    def reconnect(self, ins, timeout, group_id):
        return DisconnectRes(reason="in-process simulation complete")


class RecordingFedAvg(FedAvg):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rounds = {}
        self.history = []

    def aggregate_fit(self, server_round, results, failures):
        if failures or len(results) != self.min_fit_clients:
            raise RuntimeError(f"Flower fit round {server_round} lost a gateway.") from (
                failures[0] if failures and isinstance(failures[0], BaseException) else None)
        ordered = sorted(results, key=lambda pair: int(pair[0].cid))
        for _, update in ordered:
            if (update.metrics or type(update.num_examples) is not int
                    or update.num_examples <= 0
                    or update.parameters.tensor_type != "numpy.ndarray"
                    or not update.parameters.tensors):
                raise ValueError("Expected Flower weight tensors and a positive training count with no fit metrics.")
        aggregate, metrics = super().aggregate_fit(server_round, ordered, failures)
        self.rounds[server_round] = {
            "fit_examples_by_client": {proxy.cid: update.num_examples for proxy, update in ordered},
            "client_fit_tensor_bytes": sum(
                len(tensor) for _, update in ordered for tensor in update.parameters.tensors),
        }
        return aggregate, metrics

    def aggregate_evaluate(self, server_round, results, failures):
        if failures or len(results) != self.min_evaluate_clients:
            raise RuntimeError(f"Flower validation round {server_round} lost a gateway.") from (
                failures[0] if failures and isinstance(failures[0], BaseException) else None)
        ordered = sorted(results, key=lambda pair: int(pair[0].cid))
        for _, res in ordered:
            if (set(res.metrics) != set(CELLS)
                    or any(type(value) is not int or value < 0 for value in res.metrics.values())
                    or type(res.num_examples) is not int or res.num_examples <= 0
                    or sum(res.metrics.values()) != res.num_examples
                    or not isfinite(res.loss) or res.loss < 0):
                raise ValueError("Expected validation loss, a positive count and four matching confusion counts.")
        loss, counts = super().aggregate_evaluate(server_round, ordered, failures)
        result = summary(*(counts[cell] for cell in CELLS))
        self.history.append({"round": server_round, "validation_loss": loss,
                             **self.rounds[server_round], **result})
        return loss, {name: result[name] for name in ("macro_f1", "attack_recall")
                      if result[name] is not None}


def simulate(clients, initial, rounds):
    manager = SimpleClientManager()
    for index, client in enumerate(clients):
        manager.register(InProcessProxy(str(index), client))
    count = len(clients)
    strategy = RecordingFedAvg(
        min_fit_clients=count, min_evaluate_clients=count, min_available_clients=count,
        initial_parameters=ndarrays_to_parameters(initial), accept_failures=False,
        on_fit_config_fn=lambda n: {"round": n}, inplace=False,
        fit_metrics_aggregation_fn=lambda _: {},
        evaluate_metrics_aggregation_fn=aggregate_confusion_counts,
    )
    server = Server(client_manager=manager, strategy=strategy)
    server.set_max_workers(1)
    server.fit(num_rounds=rounds, timeout=None)
    return parameters_to_ndarrays(server.parameters), strategy.history
