"""Run from the repository root: python -m experiments --help."""
import argparse
import json
from .config import COUNTIES, SEEDS, TARGETS, roster

def main():
    parser = argparse.ArgumentParser(description='Training and evaluation for road-link traffic dynamics.')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('plan', help='Print the five-seed experiment roster; no training')
    prepare = commands.add_parser('prepare', help='Build shared caches from trusted original data')
    for flag in ('learning', 'la-test', 'output'):
        prepare.add_argument('--' + flag, required=True)
    for flag in ('orange', 'sd', 'graph', 'baseline-preprocessor'):
        prepare.add_argument('--' + flag)
    fit = commands.add_parser('fit', help='Fit/evaluate one model and seed')
    fit.add_argument('--experiment', choices=['travel-time', 'state', 'neighbor'], required=True)
    fit.add_argument('--method', choices=['fm', 'scratch', 'lightgbm', 'mlp'], required=True)
    fit.add_argument('--target', choices=TARGETS)
    fit.add_argument('--checkpoint', help='Required reused pretraining weights for the state/neighbor FM arms')
    spatial = commands.add_parser('pretrain-neighbor', help='Pretrain an encoder with neighboring-link context')
    for sub in (fit, spatial):
        sub.add_argument('--cache', required=True)
        sub.add_argument('--seed', type=int, choices=SEEDS, required=True)
        sub.add_argument('--output', required=True)
        sub.add_argument('--device', choices=['cuda'], default='cuda')
        sub.add_argument('--threads', type=int, default=2)
    embeddings = commands.add_parser('embeddings', help='Compute raw/random/learned representation controls; no training')
    embeddings.add_argument('--cache', required=True)
    embeddings.add_argument('--runs', required=True, help='Directory containing speed/, flow/, density/ same-time FM runs')
    embeddings.add_argument('--station-lanes', required=True, help='Training-derived CSV: Link_ID,station_lanes')
    embeddings.add_argument('--output', required=True)
    embeddings.add_argument('--seed', type=int, choices=SEEDS, default=42)
    embeddings.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    collect = commands.add_parser('collect', help='Validate and aggregate five-seed experiment evaluations')
    collect.add_argument('--runs', required=True)
    collect.add_argument('--cache', required=True)
    collect.add_argument('--output', required=True)
    collect.add_argument('--greenshields', help='Optional locally generated Greenshields calibration')
    args = vars(parser.parse_args())
    command = args.pop('command')
    if command == 'plan':
        print(json.dumps(list(roster()), indent=2))
    elif command == 'prepare':
        from .data import prepare
        prepare(**args)
    elif command == 'fit':
        from .training import fit
        fit(**args)
    elif command == 'pretrain-neighbor':
        from .training import pretrain_neighbor
        pretrain_neighbor(**args)
    elif command == 'embeddings':
        from .embeddings import extract
        extract(**args)
    elif command == 'collect':
        from .collect import collect
        collect(**args)
if __name__ == '__main__':
    main()
