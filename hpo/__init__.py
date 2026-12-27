"""
hpo module — automated hyperparameter optimization (HPO).

Based on the pgsn training logic, uses the Optuna framework to automatically search for the best hyperparameter combination,
with validation AUPRC_norm as the optimization objective and support for adaptive search-range expansion.

Main components:
  - hpo_search:    Optuna integration, objective function, adaptive search loop, CLI entry point
  - boundary:      search-space definition, boundary checker, range-expansion algorithms

Usage:
    # Run an HPO search
    from hpo.hpo_search import run_hpo, train_with_best_config

    best_params, auprc_norm, best_config = run_hpo(n_trials=50, train_epochs=30)

    # Train the final model with the best config
    model, final_auprc = train_with_best_config('outputs/best_config.json', epochs=100)

CLI usage:
    python -m hpo.hpo_search --n-trials 50 --epochs 30
    python -m hpo.hpo_search --config best_config.json --epochs 100
"""

from hpo.boundary import (
    SearchDimension,
    BoundaryChecker,
    create_default_search_spaces,
)

from hpo.hpo_search import (
    run_hpo,
    train_with_best_config,
)

__all__ = [
    'SearchDimension',
    'BoundaryChecker',
    'create_default_search_spaces',
    'run_hpo',
    'train_with_best_config',
]
