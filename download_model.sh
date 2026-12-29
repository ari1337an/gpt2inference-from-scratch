for file in config.json vocab.json merges.txt tokenizer.json model.safetensors; do
    curl -fL "https://huggingface.co/openai-community/gpt2/resolve/main/$file" \
    -o "models/gpt2/$file"
done