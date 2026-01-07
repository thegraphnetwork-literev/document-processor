import json

path = "outputs/checkpoint-1792/trainer_state.json"
with open(path) as f:
    state = json.load(f)

# This contains a list of dicts with log info
for log in state["log_history"]:
    print(log)

path = "outputs/checkpoint-3584/trainer_state.json"
with open(path) as f:
    state = json.load(f)

# This contains a list of dicts with log info
for log in state["log_history"]:
    print(log)

path = "outputs/checkpoint-5376/trainer_state.json"
with open(path) as f:
    state = json.load(f)

# This contains a list of dicts with log info
for log in state["log_history"]:
    print(log)