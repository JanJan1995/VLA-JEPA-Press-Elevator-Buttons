"""The user-selected online training metrics; detailed diagnostics stay local."""

PRIMARY_METRICS = (
    "action_loss",
    "wm_loss",
    "subtask_loss",
    "eval/action_loss_unweighted",
    "eval/subtask_macro_f1",
    "learning_rate",
)


def select_wandb_metrics(metrics):
    return {key: metrics[key] for key in PRIMARY_METRICS if key in metrics}
