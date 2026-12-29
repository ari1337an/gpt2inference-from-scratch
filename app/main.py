import argparse

from app.commands import command_inspect

def main():
   parser = argparse.ArgumentParser(prog="gpt2-inference",description="GPT2 Inference Engine")
   subparser = parser.add_subparsers(dest="command",required=True)

    # Inspect
   inspect_parser = subparser.add_parser("inspect",help="Inspect a safetensors model file")
   inspect_parser.add_argument("safetensors_file", help="Path to the .safetensors model file")
   inspect_parser.set_defaults(func=command_inspect)

   # Parse arguments and execute corresponding commands
   args = parser.parse_args()
   args.func(args)

if __name__ == "__main__":
    main()
