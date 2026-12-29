import json
import os 
from app.utils.tensor import Tensor 

def calculate_embeddings(safetensors_file, tokens):
    results = []

    if os.path.exists(safetensors_file) is False:
        print("Safetensor file doeesn't exists")
        return results

    with open(safetensors_file, "rb") as file:
        wte_tensor = Tensor(file,True,"wte.weight")
        wpe_tensor = Tensor(file,True,"wpe.weight")

    for position, token in enumerate(tokens):
        column = wte_tensor.shape[1]
        token_vector = wte_tensor.value[column*token:column*token+column]
        position_vector = wpe_tensor.value[position*column:position*column+column]
        embedding_i = [token_value + position_value for token_value, position_value in zip(token_vector, position_vector)]
        results.append(embedding_i)

    return results

def calculate_embeddings_from_file(safetensors_file, tokenids_file):
    with open(tokenids_file, "r", encoding="utf-8") as file:
        sample = json.load(file)
        data = calculate_embeddings(safetensors_file, sample)

    print(json.dumps(data, indent=4))

        