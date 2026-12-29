from app.utils.inspect import inspect_model_safetensors
from app.utils.embeds import calculate_embeddings_from_file

def command_inspect(args):
    inspect_model_safetensors(args.safetensors_file)

def command_embed(args):
    calculate_embeddings_from_file(args.safetensors_file, args.tokenids_file)