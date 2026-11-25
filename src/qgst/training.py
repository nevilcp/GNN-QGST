"""Train GST model variants with the configured curriculum."""

import torch

from qgst.artifacts import atomic_path, write_json
from qgst.config import VARIANTS
from qgst.data import CircuitDataset, loader, on_device
from qgst.metrics import kl_divergence
from qgst.physics import physical_parameters


def physics_loss(predicted, observed, parameters, weight):
    """Return the total loss, squared probability error, and parameter L1 penalty."""
    probability_error = (predicted - observed).square().sum(dim=1).mean()
    penalty = parameters.abs().sum(dim=1).mean()
    return probability_error + weight * penalty, probability_error, penalty


def epoch(model, batches, simulator, device, weight, parameter_count, optimizer=None):
    """Average batch statistics by circuit and update model weights if given an optimizer."""
    model.train(optimizer is not None)
    stats = torch.zeros(4, device=device)
    param_sum = torch.zeros(parameter_count, device=device)
    n = 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in batches:
            batch = on_device(batch, device)
            counts = batch["counts"]
            targets = counts / counts.sum(dim=1, keepdim=True)
            logits = model(batch)
            theta = physical_parameters(logits)
            predicted = simulator(theta, batch["sequence"])
            loss, squared_l2, physics = physics_loss(predicted, targets, theta, weight)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            batch_size = len(theta)
            kl = kl_divergence(targets, predicted.detach().clamp_min(torch.finfo(predicted.dtype).eps).log())
            stats += batch_size * torch.stack((loss.detach(), squared_l2.detach() / counts.size(1),
                                               physics.detach(), kl.mean()))
            param_sum += theta.detach().sum(dim=0)
            n += batch_size
    loss, mse, physics, kl = (stats / n).tolist()
    return {"loss": loss, "mse": mse, "l1": physics, "kl": kl, "parameters": (param_sum / n).tolist()}


def train_variants(run, config, artifact, device, outputs, scenario):
    """Fit and save each configured model and learning history."""
    simulator = scenario.simulator().to(device)
    valid = loader(CircuitDataset(artifact, "validation", scenario.gate_wires), config)
    max_depth = max(map(len, artifact["circuits"]))
    min_depth = min(map(len, artifact["circuits"]))
    bounds = (max(min_depth, max_depth // 3), max(min_depth, 2 * max_depth // 3), max_depth)
    for variant in config.variants:
        output = run / variant
        output.mkdir(exist_ok=True)
        torch.manual_seed(config.seed)
        model = scenario.build_model(variant).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
        settings = VARIANTS[variant]
        active_stage = None
        history = []
        for i in range(config.epochs):
            # Tiny smoke runs visit the final stage so every circuit type is exercised
            phase = min(2, 3 * i // config.epochs) if config.epochs >= 3 else 2
            stage = phase if settings.curriculum else 2
            weight = config.physics_weight * (phase + 1) / 3
            if stage != active_stage:
                dataset = CircuitDataset(artifact, "train", scenario.gate_wires, bounds[stage])
                training = loader(dataset, config, shuffle=True)
                active_stage = stage
            history.append({
                "epoch": i + 1, "max_depth": bounds[stage], "physics_weight": weight,
                "learning_rate": schedule.get_last_lr()[0],
                "train": epoch(model, training, simulator, device, weight, scenario.parameter_count, optimizer),
                "validation": epoch(model, valid, simulator, device, weight, scenario.parameter_count),
            })
            if settings.architecture == "graph":
                history[-1]["relations"] = [layer.weight.detach().norm(dim=(1, 2)).tolist() for layer in model.layers]
                if settings.adaln:
                    with torch.no_grad():
                        observed = on_device(next(iter(valid)), device)["inputs"]
                        modulation = [layer(observed).reshape(len(observed), 2, -1).abs().mean(dim=(0, 2)).tolist()
                                      for layer in model.modulations]
                    history[-1]["adaln"] = modulation
            schedule.step()
        write_json(output / "history.json", history)
        weights = output / "weights.pt"
        with atomic_path(weights) as temporary, temporary.open("wb") as stream:
            torch.save(model.state_dict(), stream)
        outputs.extend((output / "history.json", weights))
        print(f"Trained {variant} for {config.epochs} epochs", flush=True)
