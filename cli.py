import argparse


def main():
    import fasttrain  # noqa: F401  (unsloth 먼저 import)
    from .core import Cfg, train

    p = argparse.ArgumentParser(prog="fasttrain")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="outputs/fasttrain")
    p.add_argument("--max-seq-cap", type=int, default=2048)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--effective-batch", type=int, default=16)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--no-4bit", action="store_true")
    p.add_argument("--no-pack", action="store_true")
    p.add_argument("--no-autotune", action="store_true")
    p.add_argument("--merge", action="store_true")
    a = p.parse_args()

    train(cfg=Cfg(
        model=a.model, data=a.data, out=a.out, max_seq_cap=a.max_seq_cap,
        epochs=a.epochs, lr=a.lr, effective_batch=a.effective_batch,
        lora_r=a.lora_r, lora_alpha=a.lora_r, load_4bit=not a.no_4bit,
        pack=not a.no_pack, autotune=not a.no_autotune, merge=a.merge))


if __name__ == "__main__":
    main()
