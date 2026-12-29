from app.utils.inspect import inspect_model_safetensors


def command_inspect(args):
    inspect_model_safetensors(args.safetensors_file)