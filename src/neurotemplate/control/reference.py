"""Current policy response to one reference sample at each preview offset."""
import copy

import torch

from neurotemplate.metrics.sensitivity import numerical_sensitivity


def reference_response(policy, issued, objective, commands):
    if "R" not in policy.input_keys:
        return {}
    # Policy modules track rollout steps. Probing must leave that state alone.
    net = copy.deepcopy(policy.callable)
    evaluate_policy = getattr(net, "probe", net)
    names = objective.r_columns
    index = list(policy.input_keys).index("R")
    window = policy.input_map["R"]
    args = [torch.cat(group) for group in zip(*(inputs for inputs, _ in issued))]
    refs = args[index].reshape(len(args[index]), -1, len(names))
    lower, upper = torch.aminmax(refs.flatten(0, 1), dim=0)
    pairs = [(names.index(b.lower), names.index(b.upper)) for b in objective.bands
             if b.lower in names and b.upper in names]

    def feasible(probe):
        ok = torch.ones(len(probe), dtype=torch.bool, device=probe.device)
        for low, high in pairs:
            ok &= probe[:, low] <= probe[:, high]
        return ok

    response = {}
    for ahead in range(window["future"] + 1):
        row = window["past"] + ahead

        def evaluate(probe):
            changed = refs.clone()
            changed[:, row] = probe
            inputs = args.copy()
            inputs[index] = changed.flatten(1)
            return evaluate_policy(*inputs)[:, None, :]

        current = refs[:, row]
        response[str(ahead)] = numerical_sensitivity(
            evaluate, current, lower.expand_as(current), upper.expand_as(current),
            names, commands, feasible)
    return response


def plot_response(response, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(response["0"]), 1, squeeze=False,
                             figsize=(8, 3 * len(response["0"])), layout="constrained")
    for ax, name in zip(axes[:, 0], response["0"]):
        for side, style in [("up", "-"), ("down", "--")]:
            rows = [step[name][side]["by_delay"] for step in response.values()]
            for command in sorted(set().union(*rows)):
                ax.plot(range(len(rows)), [r.get(command, [None])[0] for r in rows],
                        style, marker=".", label=f"{command} ({side})")
        ax.set(title=name, xlabel="Preview (steps)", ylabel="Command / reference slope")
        if ax.lines:
            ax.legend()
        else:
            ax.text(.5, .5, "No supported probes", ha="center")
    fig.savefig(path)
    plt.close(fig)
