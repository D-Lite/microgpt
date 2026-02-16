# MicroGPT in Rust 🦀

A minimal GPT implementation in pure Rust, translated from Andrej Karpathy's elegant Python version. This is the complete algorithm stripped down to its essence - everything else is just efficiency.

## What is this?

This is a character-level GPT that learns to generate names (or any text) from scratch. It implements the full transformer architecture with:
- Multi-head self-attention
- Feed-forward networks  
- RMSNorm normalization
- Custom autograd engine (no PyTorch here!)
- Adam optimizer with learning rate decay

The model is tiny (configurable, default ~30K params) but demonstrates the complete GPT architecture end-to-end.

## Why Rust?

Because the original was in Python, I love Rust, and saw it as a way to try it out

## Inspiration

**Original:** [MicroGPT by Andrej Karpathy](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95)
This Rust port aims to keep that spirit - readable, educational, and dependency-light.

## Running it
```bash
cargo run --release
```

Trains on a names dataset and generates new hallucinated names. Watch it learn!

## What you'll see
```
MicroGPT by Daniel Olabemiwo
num docs: 32033
vocab size: 27
c.data = 5
d.data = 10
a.grad = 7
b.grad = 2
c.grad = 2
num params: 4192

--- Training ---
step    1 / 1000 | loss 3.2953
step  100 / 1000 | loss 2.7063
step  200 / 1000 | loss 2.9242
step  300 / 1000 | loss 3.0626
step  400 / 1000 | loss 2.0606
...

--- inference (new, hallucinated names) ---
sample  1: jania
sample  2: bilia
sample  3: marish
sample  4: danari
sample  5: sailon
sample  6: khanin
...
```

## Architecture Notes

- **Autograd from scratch:** Every operation (add, mul, relu, etc.) tracks gradients via computation graphs
- **Manual backprop:** Topological sort + reverse-mode autodiff, no framework
- **Attention mechanism:** Full multi-head self-attention with KV caching
- **Parameter efficiency:** Uses RMSNorm instead of LayerNorm (fewer params)

## Dependencies
I did use some packages to reduce some extra implementation, this however might add some overhead to the timeline. 
```toml
ndarray = "0.17.2"      # Matrix operations
rand = "0.10.0"          # RNG
rand_distr = "0.6.0"    # Normal distribution, sampling
reqwest = { version = "0.12", features = ["blocking"] }      # Download training data
``` 

## Special recognition
[Oxidized-GPT](https://github.com/hrhrprasath/Oxidized-GPT/blob/main/src/main.rs)

## Author

Rust edition by [@d-lite](https://x.com/@danielolabemiwo)  
Original Python by [@karpathy](https://github.com/karpathy)

## License

MIT - learn, modify, share freely
