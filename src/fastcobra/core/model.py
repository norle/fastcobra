from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class Model:
    S: np.ndarray  # State matrix (metabolites x reactions)
    ub: np.ndarray  # Upper bounds (per reaction)
    lb: np.ndarray  # Lower bounds (per reaction)
    reaction_ids: np.ndarray  # Reaction identifiers
    reaction_names: np.ndarray  # Reaction names
    metabolite_ids: np.ndarray  # Metabolite identifiers
    metabolite_names: np.ndarray  # Metabolite names
    c: np.ndarray  # Objective coefficients (per reaction)
    gene_reaction_matrix: np.ndarray  # Gene-reaction association matrix
    gene_ids: np.ndarray  # Gene identifiers
    gene_names: np.ndarray  # Gene names

    # Optional metadata useful for syncing to solvers:
    var_types: Optional[np.ndarray] = None  # e.g. ['C','B','I'] or None

    solver_name: str = "gurobi"

    def __post_init__(self):
        # Validate dimensions
        num_metabolites, num_reactions = self.S.shape

        assert self.ub.shape == (num_reactions,), "Upper bounds shape mismatch."
        assert self.lb.shape == (num_reactions,), "Lower bounds shape mismatch."
        assert self.reaction_ids.shape == (
            num_reactions,
        ), "Reaction IDs shape mismatch."
        assert self.reaction_names.shape == (
            num_reactions,
        ), "Reaction names shape mismatch."
        assert self.metabolite_ids.shape == (
            num_metabolites,
        ), "Metabolite IDs shape mismatch."
        assert self.metabolite_names.shape == (
            num_metabolites,
        ), "Metabolite names shape mismatch."
        assert self.c.shape == (
            num_reactions,
        ), "Objective coefficients shape mismatch."
        assert (
            self.gene_reaction_matrix.shape[1] == num_reactions
        ), "Gene-reaction matrix shape mismatch."
        assert (
            self.gene_ids.shape[0] == self.gene_reaction_matrix.shape[0]
        ), "Gene IDs shape mismatch."
        assert (
            self.gene_names.shape[0] == self.gene_reaction_matrix.shape[0]
        ), "Gene names shape mismatch."

        # Validate optional arrays if provided
        if self.var_types is not None:
            assert self.var_types.shape == (num_reactions,), "var_types shape mismatch."
