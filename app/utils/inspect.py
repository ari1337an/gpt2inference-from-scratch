import os 
import json
import struct

from app.utils.tensor import Tensor, read_safetensors_header

def inspect_model_safetensors(file_path):
    if file_path.split("/")[-1].split(".")[-1].lower() != "safetensors":
        print("Please provide a path to .safetensors file in argument!")
        return

    if not os.path.exists(file_path):
        print(".safetensors file does not in path:", file_path)
        return 

    results = []
    
    with open(file_path, "rb") as file:
        json_headers, _ = read_safetensors_header(file)
        for key in sorted(json_headers.keys()):
            if key == "__metadata__":
                continue

            cur_tensor = Tensor(file_path, False, key)

            # Prepare the inspect data 
            results.append({
                "name": key,
                "dtype": cur_tensor.dtype,
                "shape": cur_tensor.shape,
                "first": cur_tensor.value
            })

    print(json.dumps(results, indent=4))

        