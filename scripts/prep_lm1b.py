"""Build the lm1b-wrap train/test datasets once, in a single process, before DDP training.

Training (4 ranks) would otherwise have every rank tokenize LM1B at the same time and race on
save_to_disk. This calls the same dataloader.get_dataset as main.py, with the arguments
data=lm1b-wrap + model.length=128 resolve to, so it writes exactly the
<cache_dir>/lm1b_{train,test}_bs128_wrapped.dat directories that training then loads.

Usage: python scripts/prep_lm1b.py <cache_dir> [num_proc] [block_size]
"""
import sys

import omegaconf

import dataloader


def main():
    cache_dir = sys.argv[1]
    num_proc = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    block_size = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    config = omegaconf.OmegaConf.create(
        {'data': {'tokenizer_name_or_path': 'bert-base-uncased'}})
    tokenizer = dataloader.get_tokenizer(config)
    # configs/data/lm1b-wrap.yaml: wrap=True, insert_{train,valid}_eos=True; LM1B validates on 'test'.
    for mode in ('train', 'test'):
        ds = dataloader.get_dataset(
            'lm1b', tokenizer, wrap=True, mode=mode, cache_dir=cache_dir,
            insert_eos=True, block_size=block_size, num_proc=num_proc,
            streaming=False, config=config)
        print(f'{mode}: {len(ds)} rows of {block_size} tokens', flush=True)


if __name__ == '__main__':
    main()
