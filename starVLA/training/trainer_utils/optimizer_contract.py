"""Ordered optimizer identity checked before restoring partitioned state."""

def optimizer_contract(model, optimizer):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = []
    for group in optimizer.param_groups:
        groups.append({
            "name": group.get("name"),
            "parameters": [[names[id(p)], list(p.shape)] for p in group["params"]],
            "initial_lr": float(group.get("initial_lr", group["lr"])),
            "betas": list(group.get("betas", ())),
            "eps": group.get("eps"),
            "weight_decay": group.get("weight_decay"),
        })
    return {"optimizer": type(optimizer).__name__, "groups": groups}
