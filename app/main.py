import argparse

from app.commands import command_inspect, command_embed

def main():
   parser = argparse.ArgumentParser(prog="gpt2-inference",description="GPT2 Inference Engine")
   subparser = parser.add_subparsers(dest="command",required=True)

    # Inspect
   inspect_parser = subparser.add_parser("inspect",help="Inspect a safetensors model file")
   inspect_parser.add_argument("safetensors_file", help="Path to the .safetensors model file")
   inspect_parser.set_defaults(func=command_inspect)

   # Embed 
   embed_parser = subparser.add_parser("embed", help="Calculate the embedding of IDs")
   embed_parser.add_argument("safetensors_file", help="Path to the .safetensors model file")
   embed_parser.add_argument("tokenids_file", help="Path to the ids.json for calculation")
   embed_parser.set_defaults(func=command_embed)

   # Parse arguments and execute corresponding commands
   args = parser.parse_args()
   args.func(args)

if __name__ == "__main__":
    main()
