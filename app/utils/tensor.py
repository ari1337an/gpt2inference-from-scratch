import json
import os
import struct

def read_safetensors_header(buffer):
    # reading the buffers of the .safetensors
    # headersize | n-bytes of json header | remaining data
    buffer.seek(0) # first reset the cursor of reader
    header_size = struct.unpack("<Q", buffer.read(8))[0] # little-endian uint64 : https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/safetensors/safetensors-format.svg
    n_bytes_of_json = json.loads(buffer.read(header_size).decode("utf-8"))
    return n_bytes_of_json, header_size

class Tensor:
    def __init__(self, file_buffer=None, load_full=True, key=None, shape=(1,1), dtype="F32", values=None):
        # Default initializations
        self.shape = shape
        self.dtype = dtype
        self.value = values if values is not None else [1.0]

        if file_buffer is not None and key is not None:
            self.load_tensor(file_buffer=file_buffer, key=key, load_full=load_full)

    def load_tensor(self, file_buffer, key, load_full=True):
        n_bytes_of_json, header_size = read_safetensors_header(file_buffer)
        start, end = n_bytes_of_json[key]["data_offsets"]

        # Change the cursor of reading buffer
        file_buffer.seek(8+header_size+start) # change cursor of reading item
        cnt = min((end-start) // 4, 4) if load_full is not True else ((end-start) // 4)
        tensor_bytes = file_buffer.read(cnt*4) # we only need "cnt" items and each is 4 bytes (F32) so *4
        item = struct.unpack(f"<{cnt}{"f" if n_bytes_of_json[key]["dtype"] == "F32" else "i"}", tensor_bytes) # read at max cnt items from the tensor bytes 

        self.value = item
        self.dtype = n_bytes_of_json[key]["dtype"]
        self.shape = n_bytes_of_json[key]["shape"]
            