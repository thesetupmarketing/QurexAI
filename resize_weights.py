import torch

model_path = r"D:\OWN AI\junaidAI\storage\model_versions\model.bin"
state_dict = torch.load(model_path)

vocab_size = 5840

if state_dict['embedding.weight'].shape[0] > vocab_size:
    state_dict['embedding.weight'] = state_dict['embedding.weight'][:vocab_size, :]

if state_dict['prediction_layer.weight'].shape[0] > vocab_size:
    state_dict['prediction_layer.weight'] = state_dict['prediction_layer.weight'][:vocab_size, :]
    if 'prediction_layer.bias' in state_dict:
        state_dict['prediction_layer.bias'] = state_dict['prediction_layer.bias'][:vocab_size]

torch.save(state_dict, model_path)
print("Weights successfully resized to 5840 to match the new tokenizer!")
