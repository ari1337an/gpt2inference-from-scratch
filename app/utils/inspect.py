import os 
import json
import struct

def inspect_model_safetensors(file_path):
    if file_path.split("/")[-1].split(".")[-1].lower() != "safetensors":
        print("Please provide a path to .safetensors file in argument!")
        return

    if not os.path.exists(file_path):
        print(".safetensors file does not in path:", file_path)
        return 

    results = []
    
    with open(file_path, "rb") as file:
        # reading the buffers of the .safetensors
        # headersize | n-bytes of json header | remaining data
        header_size = struct.unpack("<Q", file.read(8))[0] # little-endian uint64 : https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/safetensors/safetensors-format.svg
        n_bytes_of_json = json.loads(file.read(header_size).decode("utf-8"))
        for key in sorted(n_bytes_of_json.keys(),reverse=False):
            if key == "__metadata__":
                continue

            start, end = n_bytes_of_json[key]["data_offsets"]

            # Change the cursor of reading buffer
            file.seek(8+header_size+start) # change cursor of reading item
            cnt = min((end-start) // 4, 4) # at max 4 items
            tensor_bytes = file.read(cnt*4) # we only need "cnt" items and each is 4 bytes (F32) so *4
            item = struct.unpack(f"<{cnt}{"f" if n_bytes_of_json[key]["dtype"] == "F32" else "i"}", tensor_bytes) # read at max cnt items from the tensor bytes

            # Prepare the inspect data 
            results.append({
                "name": key,
                "dtype": n_bytes_of_json[key]["dtype"],
                "shape": n_bytes_of_json[key]["shape"],
                "first": item
            })

    print(json.dumps(results, indent=4))

        