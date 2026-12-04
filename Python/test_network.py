import torch

from networks import ActorCritic


model = ActorCritic()

state = torch.zeros(1, 29)

action, raw_action, log_prob, value = (
    model.act(state)
)

print("State:", state.shape)
print("Action:", action)
print("Action Shape:", action.shape)
print("Raw Action:", raw_action)
print("Log Probability:", log_prob)
print("Value:", value)

assert action.shape == (1, 6)
assert torch.isfinite(action).all()
assert torch.isfinite(log_prob).all()
assert torch.isfinite(value).all()
assert (action.abs() <= 1).all()

new_log_prob, entropy, new_value = (
    model.evaluate_actions(state, raw_action)
)

assert torch.allclose(log_prob, new_log_prob)

print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)

print("Network test completed!")